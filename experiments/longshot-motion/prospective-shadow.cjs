'use strict';
const {normalizeOdds}=require('./longshot-motion.cjs');
const {candidateModel}=require('./dedicated-hole.cjs');
const clock=s=>/^(?:[01]\d|2[0-3]):[0-5]\d$/.test(s||'')?+s.slice(0,2)*60+ +s.slice(3,5):NaN;
const key=r=>[Number(r.jcd),Number(r.rno)].join('-');
const goodDay=d=>/^\d{4}-\d{2}-\d{2}$/.test(d);
function chooseDay(day,logs,odds,model){
  if(!goodDay(day)||day<model.asOf)throw Error('date before frozen model');
  const first=new Map(),book=new Map();
  for(const r of logs){
    if(r.day!==day||!Number.isInteger(Number(r.jcd))||Number(r.jcd)<1||Number(r.jcd)>24||!Number.isInteger(Number(r.rno))||Number(r.rno)<1||Number(r.rno)>12)continue;
    const k=key(r), t=Date.parse(r.at), d=clock(r.deadline);
    const mins=(Date.parse(day+'T'+r.deadline+':00+09:00')-t)/60000;
    if(!Number.isFinite(d)||!(mins>=5&&mins<=25)||t<=(first.get(k)?.t??-1))continue;
    first.set(k,{r,t,d});
  }
  const skipped=[...first.entries()].filter(([,f])=>f.r.state==='skip'&&f.r.version==='2.1'&&f.r.model==='main'&&f.r.evidence?.complete);
  const allowed=new Map(skipped);
  for(const o of odds){
    if(o.day!==day)continue;
    const k=key(o), f=allowed.get(k), t=clock(o.at);
    if(!f||!(t<f.d-5&&t>=f.d-20)||t<=(book.get(k)?.t??-1)||!normalizeOdds(o.odds3t))continue;
    book.set(k,{o,t});
  }
  let noOdds=0,noInputs=0,noBand=0;
  const picks=[];
  for(const [k,{r}] of skipped){
    const b=book.get(k);if(!b){noOdds++;continue;}
    const m=candidateModel(r,b.o.odds3t,model);if(!m){noInputs++;continue;}
    if(!m.predictions.length){noBand++;continue;}
    const pick=tag=>[...m.predictions].sort((a,b)=>b[tag]-a[tag]||b.market-a.market||a.c.localeCompare(b.c))
      .slice(0,5).map(({c,o})=>({c,o}));
    const pairs={market:pick('market'),winnerFirst:pick('winnerFirst')};
    picks.push({key:k,n:pairs.market.length,oddsAt:b.o.at,...pairs});
  }
  picks.sort((a,b)=>a.key.localeCompare(b.key));
  return {day,totalLogs:first.size,skipAtCutoff:skipped.length,noOdds,noInputs,noBand,
    incompatibleVersion:[...first.values()].filter(x=>x.r.version!=='2.1').length,picks};
}
const validCombo=s=>/^[1-6]-[1-6]-[1-6]$/.test(s||'')&&new Set(s.split('-')).size===3;
function settleDay(choices,results){
  const pending=[], settled=[];
  for(const p of choices.picks){
    const y=results[p.key], combo=y?.tri, pay=y?.tri_pay;
    if(!validCombo(combo)||!Number.isFinite(pay)||pay<=0){pending.push(p.key);continue;}
    const row={key:p.key,n:p.n,market:0,winnerFirst:0};
    for(const k of ['market','winnerFirst'])if(p[k].some(x=>x.c===combo))row[k]=pay;
    settled.push(row);
  }
  return {day:choices.day,totalLogs:choices.totalLogs,skipAtCutoff:choices.skipAtCutoff,noOdds:choices.noOdds,noInputs:choices.noInputs,noBand:choices.noBand,
    incompatibleVersion:choices.incompatibleVersion,selected:choices.picks.length,pending,settled};
}
function aggregate(days){
  const unique=new Set();
  for(const d of days){if(unique.has(d.day))throw Error('duplicate day '+d.day);unique.add(d.day);}
  const rows=days.flatMap(x=>x.settled), slots=rows.reduce((n,r)=>n+r.n,0);
  const methods=['market','winnerFirst'], out={};
  for(const m of methods){
    const paid=rows.reduce((a,r)=>a+r[m],0),big=rows.reduce((a,r)=>a&&a[m]>=r[m]?a:r,null);
    const cut=big&&big[m]>0?big:null;
    out[m]={hit:rows.filter(r=>r[m]>0).length,high:rows.filter(r=>r[m]>=7000).length,
      paid,roi:slots?paid/slots:null,ownLargestRemoved:slots-(cut?.n??0)>0?(paid-(cut?.[m]??0))/(slots-(cut?.n??0)):null};
  }
  const biggestEdge=rows.reduce((a,r)=>a&&a.winnerFirst-a.market>=r.winnerFirst-r.market?a:r,null);
  const cut=biggestEdge&&biggestEdge.winnerFirst>biggestEdge.market?biggestEdge:null;
  const edgeUnits=slots-(cut?.n??0);
  const sharedCut=Object.fromEntries(methods.map(m=>[m,edgeUnits>0?(out[m].paid-(cut?.[m]??0))/edgeUnits:null]));
  return {days:days.length,races:rows.length,slots,pending:days.reduce((n,d)=>n+d.pending.length,0),...out,sharedCut,
    passes:rows.length>0&&out.winnerFirst.high>out.market.high&&edgeUnits>0&&sharedCut.winnerFirst>sharedCut.market};
}
module.exports={chooseDay,settleDay,aggregate};
if(typeof process!=='undefined'&&require.main===module){
  const fs=require('node:fs');
  const [date,resultPath,logPath,oddsPath]=process.argv.slice(2);
  if(!date||!resultPath||!logPath||!oddsPath){console.error('Usage: node prospective-shadow.cjs DATE DAY_RESULTS.json LIVE_LOG.jsonl ODDS_HISTORY.jsonl');process.exit(2);}
  const jsonl=p=>fs.readFileSync(p,'utf8').split(/\r?\n/).filter(x=>x.trim()).map(JSON.parse);
  const chosen=chooseDay(date,jsonl(logPath),jsonl(oddsPath),require('./frozen-priors.json'));
  const settled=settleDay(chosen,JSON.parse(fs.readFileSync(resultPath,'utf8')));
  console.log(JSON.stringify({settled,summary:aggregate([settled])},null,2));
}
