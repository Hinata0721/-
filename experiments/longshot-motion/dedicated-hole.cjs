'use strict';
const {normalizeOdds,restProb}=require('./longshot-motion.cjs');
const {fit,pattern,weather,risk}=require('./historical-priors.cjs');
const kind=['market','winnerFirst','marketVenue','dedicatedVenue','dedicatedWind','softVenue','diverseVenue'];
const key=r=>[r.day,Number(r.jcd),Number(r.rno)].join('/');
const clock=s=>/^(?:[01]\d|2[0-3]):[0-5]\d$/.test(s||'')?+s.slice(0,2)*60+ +s.slice(3,5):NaN;
const sum=a=>a.reduce((x,y)=>x+y,0);
const floor=70,ceil=300;

function candidateModel(log,odds,params){
  const q=normalizeOdds(odds), p=restProb(log);
  if(!q||!p)return null;
  const marketFirst=Array(7).fill(0);
  for(const [c,x] of Object.entries(q))marketFirst[Number(c[0])]+=x;
  const first=log.win_probs.map(x=>Math.max(.001,x)),z=sum(first);
  const venue=params.venue[log.jcd], wind=weather(log.wx?.wind);
  const predictions=Object.entries(odds).filter(([,o])=>floor<=o&&o<=ceil).map(([c,o])=>{
    const a=Number(c[0]),ma=marketFirst[a],pa=first[a-1]/z;
    const w=Math.sqrt(ma*pa)*q[c]/ma;
    const g=pattern(c),vt=venue?.tilt[g]??1,wt=wind===null?vt:(venue?.byWind[wind]?.tilt[g]??vt);
    return {c,o,market:q[c],winnerFirst:w,marketVenue:q[c]*vt,dedicatedVenue:w*vt,dedicatedWind:w*wt,softVenue:w*Math.pow(vt,.35),diverseVenue:w*Math.pow(vt,.35)};
  });
  return {mass:sum(predictions.map(p=>p.market)),predictions,siteRisk:risk(params,log.jcd,log.wx?.wind,'venue'),
    weatherRisk:risk(params,log.jcd,log.wx?.wind,'venueWind')};
}
function frames(records,logs,odds,params){
  const y=new Map(records.filter(r=>Number.isFinite(r.tri_pay)&&r.tri_pay>0&&r.result).map(r=>[key(r),r]));
  const logByKey=new Map(),oddsByKey=new Map();
  for(const log of logs){
    const k=key(log),d=clock(log.deadline),t=Date.parse(log.at);
    if(!y.has(k)||log.day<params.asOf||!Number.isFinite(d)||!Number.isFinite(t))continue;
    const n=(Date.parse(log.day+'T'+log.deadline+':00+09:00')-t)/60000;
    if(n>=5&&n<=25&&t>(logByKey.get(k)?.t??-1))logByKey.set(k,{log,t,d});
  }
  for(const o of odds){
    const k=key(o),f=logByKey.get(k),t=clock(o.at);
    if(f&&t<f.d-5&&t>=f.d-20&&t>(oddsByKey.get(k)?.t??-1)&&normalizeOdds(o.odds3t))oddsByKey.set(k,{odds:o.odds3t,t});
  }
  const out=[];
  for(const [k,{log}] of logByKey){
    if(log.state!=='skip'||log.version!=='2.1'||log.model!=='main'||!log.evidence?.complete)continue;
    const book=oddsByKey.get(k)?.odds;if(!book)continue;
    const model=candidateModel(log,book,params);
    if(!model||!model.predictions.length)continue;
    out.push({key:k,day:log.day,log,model,settle:y.get(k),trueOdds:book[y.get(k).result]});
  }
  return out;
}
function summary(rows,method){
  let slots=0,hit=0,paid=0,high=0,strict=0,max=0,unitsMax=0,caseInBand=0;const day={},wins=[];
  for(const r of rows){
    const dd=day[r.day]??={n:0,slots:0,hit:0,high:0,paid:0};
    dd.n++;
    if(r.trueOdds>=floor&&r.trueOdds<=ceil)caseInBand++;

    const ordered=[...r.model.predictions].sort((a,b)=>b[method]-a[method]||b.market-a.market||a.c.localeCompare(b.c));
    // 探索対照: 同じ1着艇に偏り過ぎない。選べる範囲では上位3点まで。
    const picked=[];
    const used={};
    for(const p of ordered){
      if(picked.length===5)break;
      if(method==='diverseVenue'&&(used[p.c[0]]??0)>=3)continue;
      picked.push(p);used[p.c[0]]=(used[p.c[0]]??0)+1;
    }
    if(method==='diverseVenue'&&picked.length<5)
      for(const p of ordered){if(picked.length===5)break;if(!picked.includes(p))picked.push(p);}

    slots+=picked.length;dd.slots+=picked.length;
    const match=picked.find(p=>p.c===r.settle.result);if(!match)continue;
    const pay=r.settle.tri_pay;
    hit++;dd.hit++;dd.paid+=pay;paid+=pay;
    if(pay>=7000){high++;dd.high++;}
    if(pay>=7000&&pay<=30000)strict++;
    if(pay>max){max=pay;unitsMax=picked.length}
    wins.push({key:r.key,venue:r.log.venue,odds:match.o,pay});
  }
  return {n:rows.length,slots,caseInBand,hit,high,strict,paid,virtualReturn:slots?paid/slots:null,
    withoutBiggest:slots>unitsMax?(paid-max)/(slots-unitsMax):null,day,wins};
}
function scenarios(rows,holdout){
  const full=Object.fromEntries(kind.map(k=>[k,summary(rows,k)]));
  const train=rows.filter(x=>x.day<holdout),test=rows.filter(x=>x.day===holdout);
  const q=score=>train.map(score).sort((a,b)=>b-a)[Math.ceil(train.length*.25)-1];
  const f1=r=>r.model.mass,f2=r=>r.model.mass*Math.sqrt(r.model.weatherRisk);
  const gates={};
  if(train.length&&test.length)for(const [k,f] of Object.entries({marketMass:f1,marketMassPlusHistory:f2})){
    const cutoff=q(f),active=test.filter(x=>f(x)>=cutoff);
    gates[k]={cutoff,market:summary(active,'market'),dedicatedWind:summary(active,'dedicatedWind'),winnerFirst:summary(active,'winnerFirst')};
  }
  return {full,holdout,trainGate:train.length,testGate:test.length,gates};
}
module.exports={candidateModel,frames,summary,scenarios};
if(typeof process!=='undefined'&&require.main===module){
  const fs=require('node:fs');
  const sep=process.argv.indexOf('--',5);
  if(sep<6||sep===process.argv.length-1){console.error('Usage: node dedicated-hole.cjs HISTORY.json HOLDOUT_DAY LIVE_RECORD.json LOG... -- ODDS...');process.exit(2);}
  const j=p=>JSON.parse(fs.readFileSync(p,'utf8'));
  const jsonl=p=>fs.readFileSync(p,'utf8').split(/\r?\n/).filter(x=>x.trim()).map(JSON.parse);
  const model=fit(j(process.argv[2]).races,'2026-12-04'), day=process.argv[3],rec=j(process.argv[4]).races;
  const logs=process.argv.slice(5,sep).flatMap(jsonl),odds=process.argv.slice(sep+1).flatMap(jsonl);
  console.log(JSON.stringify(scenarios(frames(rec,logs,odds,model),day),null,2));
}
