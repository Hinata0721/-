'use strict';

const bands = [[100,200],[100,600],[600,Infinity]];
const perms = new Set(Array.from({length:6},(_,i)=>i+1).flatMap(a=>
  Array.from({length:6},(_,i)=>i+1).filter(b=>b!==a).flatMap(b=>
    Array.from({length:6},(_,i)=>i+1).filter(c=>c!==a&&c!==b).map(c=>[a,b,c].join('-')))));
const clock = s => /^(?:[01]\d|2[0-3]):[0-5]\d$/.test(s||'') ? +s.slice(0,2)*60+ +s.slice(3,5) : NaN;
const key = r => [r.day,Number(r.jcd),Number(r.rno)].join('/');
const sum = xs => xs.reduce((a,b)=>a+b,0);
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
function normalizeOdds(odds) {
  if(!odds || Object.keys(odds).length!==120) return null;
  if([...perms].some(c=>!Number.isFinite(odds[c])||odds[c]<=0)) return null;
  const z=sum([...perms].map(c=>1/odds[c]));
  return Object.fromEntries([...perms].map(c=>[c,(1/odds[c])/z]));
}
function restProb(r) {
  const v=r.win_probs;
  if(v?.length!==6||!v.every(x=>Number.isFinite(x)&&x>=0)) return null;
  const strengths=v.map(x=>Math.max(.001,x)), total=sum(strengths);
  const w=strengths.map(x=>x/total);
  const sh=r.shadow??{}, c=sh.combos18, p=sh.probs18;
  if(c?.length!==18||p?.length!==18||new Set(c).size!==18||!c.every(t=>perms.has(t))||!p.every(t=>Number.isFinite(t)&&t>0)||sum(p)>=1)return null;
  const fixed=new Map(c.map((x,i)=>[x,p[i]])), mass=1-sum(p), tail=new Map();
  for(const combo of perms)if(!fixed.has(combo)) {
    const [a,b,d]=combo.split('-').map(n=>w[Number(n)-1]);
    tail.set(combo,a*b*d/((1-a)*(1-a-b)));
  }
  const z=sum([...tail.values()]);if(!(z>0))return null;
  return Object.fromEntries([...fixed,...[...tail].map(([c,p])=>[c,p*mass/z])]);
}
function frames(records, logs, odds) {
  const outcome=new Map(records.filter(x=>perms.has(x.result)&&Number.isFinite(x.tri_pay)&&x.tri_pay>0).map(r=>[key(r),r]));
  const latest=new Map(), snapshots=new Map();
  for(const r of logs) {
    const k=key(r), deadline=clock(r.deadline), at=Date.parse(r.at);
    if(!Number.isFinite(deadline)||!Number.isFinite(at)||!outcome.has(k))continue;
    const dt=(Date.parse(r.day+'T'+r.deadline+':00+09:00')-at)/60000;
    if(dt<5||dt>25)continue;
    if(!latest.has(k)||at>latest.get(k).at)latest.set(k,{r,at,deadline});
  }
  for(const o of odds) {
    const k=key(o), f=latest.get(k), time=clock(o.at);
    if(!f||!(time<f.deadline-5&&time>=f.deadline-35))continue;
    const prob=normalizeOdds(o.odds3t);if(!prob)continue;
    const a=snapshots.get(k)||new Map();
    if(!a.has(time))a.set(time,{time,odds:o.odds3t,prob});
    snapshots.set(k,a);
  }
  const out=[], counts={loggedSkipped:0,lateOdds:0,twoSnapshots:0};
  for(const [k,{r,deadline}] of latest) {
    if(r.state!=='skip'||r.version!=='2.1'||r.model!=='main'||!r.evidence?.complete)continue;
    const model=restProb(r);if(!model)continue;
    counts.loggedSkipped++;
    const a=[...(snapshots.get(k)?.values()??[])].sort((a,b)=>b.time-a.time);
    if(!a.length||a[0].time<deadline-20)continue;
    counts.lateOdds++;
    const late=a[0],old=a.find(x=>late.time-x.time>=5&&late.time-x.time<=20);
    if(!old)continue;
    counts.twoSnapshots++;
    out.push({r,late,old,model,result:outcome.get(k)});
  }
  return {out,counts};
}
function candidates(f,lo,hi) {
  const gap=f.late.time-f.old.time;
  return [...perms].filter(c=>f.late.odds[c]>=lo&&f.late.odds[c]<hi)
    .map(c=>{
      const market=f.late.prob[c],model=f.model[c];
      const staticScore=.5*Math.log(market)+.5*Math.log(model);
      const motion=clamp(Math.log(market/f.old.prob[c])*10/gap,-Math.log(2),Math.log(2));
      return {c,odds:f.late.odds[c],market,motion,static:staticScore,flow:staticScore+.5*motion};
    });
}
function replay(records,logs,odds) {
  const {out,counts}=frames(records,logs,odds);
  const result=[];
  for(const [lo,hi] of bands){
    const stats={};
    for(const method of ['market','static','flow']){
      const days={}, trace=[]; let n=0,hit=0,high=0,paid=0,max=0,top3=0,reachable=0;
      for(const f of out){
        const d=days[f.r.day]??=( {n:0,hit:0,high:0,paid:0} );
        const pool=candidates(f,lo,hi);if(!pool.length)continue;
        const sorted=pool.sort((a,b)=>b[method]-a[method]||b.market-a.market||a.c.localeCompare(b.c));
        const rank=sorted.findIndex(x=>x.c===f.result.result)+1; if(rank>0)reachable++;
        if(rank>0&&rank<=3)top3++;
        const best=sorted[0];n++; d.n++;
        trace.push({key:key(f.r),c:best.c,odds:best.odds,hit:rank===1});
        if(rank!==1)continue;
        hit++;d.hit++;
        if(f.result.tri_pay>=lo*100&&f.result.tri_pay<hi*100){high++;d.high++;}
        paid+=f.result.tri_pay;d.paid+=f.result.tri_pay;max=Math.max(max,f.result.tri_pay);
      }
      stats[method]={n,hit,high,top3,reachable,paid,max,roi:n?paid/n:null,roiNoBiggest:n>(max>0?1:0)?(paid-max)/(n-(max>0?1:0)):null,days,trace};
    }
    const lookup=new Map(stats.market.trace.map(r=>[r.key,r]));let flips=0,gains=0,losses=0;
    for(const r of stats.flow.trace){const m=lookup.get(r.key);if(m.c!==r.c)flips++;if(r.hit&&!m.hit)gains++;if(!r.hit&&m.hit)losses++;}
    result.push({floor:lo,ceiling:Number.isFinite(hi)?hi:null,stats,flowVsMarket:{flips,gains,losses}});
  }
  return {counts,methods:result};
}
module.exports={normalizeOdds,restProb,frames,replay};
if(typeof process!=='undefined'&&typeof require==='function'&&require.main===module){
  const fs=require('node:fs');
  const p=process.argv[2];
  if(!p){console.error('Usage: node longshot-motion.cjs LIVE_RECORD.json LOG... -- ODDS...');process.exit(2)}
  const sep=process.argv.indexOf('--',3);
  if(sep<4||sep===process.argv.length-1){console.error('Supply at least one JSONL file before and after --');process.exit(2)}
  const jsonl=f=>fs.readFileSync(f,'utf8').split(/\r?\n/).filter(s=>s.trim()).map(JSON.parse);
  const result=replay(JSON.parse(fs.readFileSync(p,'utf8')).races,process.argv.slice(3,sep).flatMap(jsonl),process.argv.slice(sep+1).flatMap(jsonl));
  console.log(JSON.stringify(result,null,2));
}
