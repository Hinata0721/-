'use strict';

const {normalizeOdds,restProb}=require('./longshot-motion.cjs');
const clock=s=>/^(?:[01]\d|2[0-3]):[0-5]\d$/.test(s||'')?+s.slice(0,2)*60+ +s.slice(3,5):NaN;
const key=r=>[r.day,Number(r.jcd),Number(r.rno)].join('/');
const methods=['market','model','geometric','winnerFirst'];
const sum=a=>a.reduce((x,y)=>x+y,0);
function evaluate(records,logs,odds,minutes=5,floor=600,state='skip',ceiling=Infinity,excludeFirst=0){
  if(!['skip','bet'].includes(state)||!Number.isInteger(minutes)||minutes<1||minutes>20||!Number.isFinite(floor)||floor<1||!(ceiling>=floor))throw Error('bad cutoff or floor');
  const actual=new Map(records.filter(r=>typeof r.result==='string'&&Number.isFinite(r.tri_pay)&&r.tri_pay>0).map(r=>[key(r),r]));
  const last=new Map(),book=new Map();
  for(const r of logs) {
    const k=key(r),d=clock(r.deadline),t=Date.parse(r.at);
    if(!actual.has(k)||!Number.isFinite(d)||!Number.isFinite(t))continue;
    const age=(Date.parse(r.day+'T'+r.deadline+':00+09:00')-t)/60000;
    if(!(age>=minutes&&age<=25))continue;
    if(!last.has(k)||t>last.get(k).t)last.set(k,{r,t,d});
  }
  for(const o of odds) {
    const k=key(o),f=last.get(k),t=clock(o.at);
    if(!f||!(t<f.d-minutes&&t>=f.d-20)||t<=(book.get(k)?.t??-1))continue;
    const prob=normalizeOdds(o.odds3t);if(prob)book.set(k,{t,prob,odds:o.odds3t});
  }
  const outcomes={eligible:0,candidateRaces:0,correctInBand:0,correctInBandAndFinalHigh:0,finalHigh:0},byDay={};
  const ranking=Object.fromEntries(methods.map(k=>[k,{n:0,hit:0,high:0,top3:0,paid:0,max:0,dates:{},wins:[]}]));
  const detail=[];
  for(const [k,{r,d}] of last){
    if(r.state!==state||r.version!=='2.1'||r.model!=='main'||!r.evidence?.complete)continue;
    const m=book.get(k),p=restProb(r);if(!m||!p)continue;
    const y=actual.get(k),actualOdds=m.odds[y.result];
    if(!Number.isFinite(actualOdds))continue;
    const date=byDay[r.day]??={eligible:0,candidateRaces:0,correctInBand:0,correctInBandAndFinalHigh:0,finalHigh:0};
    date.eligible++;outcomes.eligible++;
    const before=actualOdds>=floor&&actualOdds<=ceiling,after=y.tri_pay>=floor*100;
    if(before){date.correctInBand++;outcomes.correctInBand++;}
    if(after){date.finalHigh++;outcomes.finalHigh++;}
    if(before&&after){date.correctInBandAndFinalHigh++;outcomes.correctInBandAndFinalHigh++;}
    const firstMarket=Array(7).fill(0);
    for(const [c,q] of Object.entries(m.prob))firstMarket[Number(c[0])]+=q;
    const firstModel=r.win_probs.map(x=>Math.max(.001,x));
    const z=sum(firstModel);
    const pool=Object.entries(m.odds).filter(([c,o])=>o>=floor&&o<=ceiling&&!(r.combos??[]).slice(0,excludeFirst).includes(c)).map(([c,o])=>{
      const a=Number(c[0]),market=m.prob[c],model=p[c],ma=firstMarket[a],pa=firstModel[a-1]/z;
      return {c,o,market,model,geometric:Math.sqrt(market*model),winnerFirst:Math.sqrt(ma*pa)*market/ma};
    });
    if(!pool.length)continue;
    date.candidateRaces++;outcomes.candidateRaces++;
    const oldRank=r.combos?.indexOf(y.result)+1;const signal={marketMass:sum(pool.map(c=>c.market)),modelMass:sum(pool.map(c=>c.model)),
      marketFav:Math.max(...firstMarket),modelFav:Math.max(...firstModel)/z,
      wind:Number.isFinite(r.wx?.wind)?r.wx.wind:0,
      bestMarket:Math.max(...pool.map(c=>c.market)),bestWinnerFirst:Math.max(...pool.map(c=>c.winnerFirst))};
    const trace={key:k,signal,actualInBand:before,actualHigh:after,actualOdds,actualPay:y.tri_pay,alreadyIn13:oldRank>0,originalHole:oldRank>=9&&oldRank<=13,baseRank:oldRank,eligibleCount:pool.length,originalInBandHoles:(r.combos??[]).slice(8,13).filter(c=>m.odds[c]>=floor&&m.odds[c]<=ceiling).length,picks:{}};
    for(const method of methods){
      const s=ranking[method],dd=s.dates[r.day]??={n:0,hit:0,high:0};
      const sorted=[...pool].sort((a,b)=>b[method]-a[method]||b.market-a.market||a.c.localeCompare(b.c));
      const rank=sorted.findIndex(x=>x.c===y.result)+1;
      s.n++;dd.n++;
      if(rank>=1&&rank<=3)s.top3++;
      trace.picks[method]={rank,combo:sorted[0].c,odds:sorted[0].o,top5:sorted.slice(0,5).map(({c,o})=>({combo:c,odds:o}))};
      if(rank===1){
        s.hit++;dd.hit++;
        if(after){s.high++;dd.high++;}
        s.paid+=y.tri_pay;s.max=Math.max(s.max,y.tri_pay);
        s.wins.push({day:r.day,venue:r.venue,rno:r.rno,odds:actualOdds,pay:y.tri_pay});
      }
    }
    detail.push(trace);
  }
  for(const s of Object.values(ranking)){
    s.virtualReturn=s.n?s.paid/s.n:null;
    const n=s.n-(s.max>0?1:0);
    s.withoutBiggest=n?(s.paid-s.max)/n:null;
  }
  return {state,floor,ceiling:Number.isFinite(ceiling)?ceiling:null,minutes,outcomes,byDay,ranking,detail};
}
module.exports={evaluate};
if(typeof process!=='undefined'&&require.main===module){
  const fs=require('node:fs');
  const sep=process.argv.indexOf('--',3);
  if(sep<4||sep===process.argv.length-1){console.error('Usage: node longshot-high-odds.cjs LIVE_RECORD.json LOG... -- ODDS...');process.exit(2);}
  const jsonl=f=>fs.readFileSync(f,'utf8').split(/\r?\n/).filter(x=>x.trim()).map(JSON.parse);
  const rec=JSON.parse(fs.readFileSync(process.argv[2],'utf8')).races;
  const logs=process.argv.slice(3,sep).flatMap(jsonl),odds=process.argv.slice(sep+1).flatMap(jsonl);
  console.log(JSON.stringify(['skip','bet'].flatMap(state=>[10,5,1].flatMap(t=>[[70,300],[70,99.9],[100,149.9],[150,199.9],[200,300],[100,Infinity],[600,Infinity]].map(([floor,ceiling])=>evaluate(rec,logs,odds,t,floor,state,ceiling)))),null,2));
}
