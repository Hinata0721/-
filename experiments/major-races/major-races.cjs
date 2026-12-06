'use strict';
const stages=['regular','preliminary','semifinal','final','trial1','trial2','ranking','trial'];
const lanes=[1,2,3,4,5,6];
const triples=lanes.flatMap(a=>lanes.filter(b=>b!==a).flatMap(b=>lanes.filter(c=>c!==a&&c!==b).map(c=>[a,b,c].join('-'))));
const comboIndex=new Map(triples.map((s,i)=>[s,i]));
const nCombos=triples.length;
const uniform=Array(nCombos).fill(1/nCombos);
const dateKey=r=>[r.day,r.jcd,r.rno].join('/');
const eventKey=(d,j)=>d+'/'+j;
const newC=()=>({v:new Float64Array(nCombos),n:0});
const measureList=['venue','ordinaryRound','grade','gradeRound','eventRound'];
const isoDate=d=>new Date(d+'T00:00:00Z');
function scheduleIndex(calendar){
  const idx=new Map();
  for(const e of calendar){
    if(!['SG','PG1','G1','G2'].includes(e.grade)||!Number.isInteger(e.jcd)||e.jcd<1||e.jcd>24)throw Error('invalid calendar row');
    const a=+isoDate(e.a),b=+isoDate(e.b);
    if(!Number.isFinite(a)||!(b>=a)||b-a>14*86400000)throw Error('invalid calendar window');
    for(let t=a;t<=b;t+=86400000){
      const d=new Date(t).toISOString().slice(0,10),k=eventKey(d,e.jcd);
      const events=idx.get(k)??[];
      events.push(e);idx.set(k,events);
    }
  }
  return idx;
}
function ordinary(name){
  if(/準優勝戦|準優戦/.test(name))return 'semifinal';
  if(/優勝戦/.test(name)&&!/準優|進出|選抜/.test(name))return 'final';
  if(/予選|ドリーム/.test(name))return 'preliminary';
  return 'regular';
}
function classify(r,meta,idx){
  if(!meta)return {grade:'unknown',tag:'unknown',phase:'unknown'};
  const [title,name]=meta;
  const event=idx.get(eventKey(r.day,r.jcd))??[];
  if(event.some(e=>e.type==='GP')){
    if(/トライアル(?:1|Ⅰ)/.test(name))return {grade:'SG',tag:'GP_MAIN',phase:'trial1'};
    if(/トライアル(?:2|Ⅱ)/.test(name))return {grade:'SG',tag:'GP_MAIN',phase:'trial2'};
    if(/^GP優勝戦/.test(name))return {grade:'SG',tag:'GP_MAIN',phase:'final'};
    if(/順位決定戦/.test(name))return {grade:'SG',tag:'GP_MAIN',phase:'ranking'};
    return {grade:'SG',tag:'GP_SERIES',phase:ordinary(name)};
  }
  if(event.some(e=>e.type==='QC')){
    if(/トライアル/.test(name))return {grade:'PG1',tag:'QC_MAIN',phase:'trial'};
    if(/賞金女王決定|QC優勝戦/.test(name))return {grade:'PG1',tag:'QC_MAIN',phase:'final'};
    if(/順位決定戦/.test(name))return {grade:'PG1',tag:'QC_MAIN',phase:'ranking'};
    return {grade:'G3-series',tag:'QC_SERIES',phase:ordinary(name)};
  }
  if(event.some(e=>e.type==='CC'||e.type==='LCC')||/レディース(?:CC|チャレンジカップ)/i.test(title)&&/チャレンジカップ/.test(title)){
    return {grade:'mixed',tag:'CHALLENGE_MIXED',phase:ordinary(name)};
  }
  const grades=[...new Set(event.map(e=>e.grade))];
  if(grades.length===1)return {grade:grades[0],tag:grades[0],phase:ordinary(name)};
  if(grades.length>1)return {grade:'mixed',tag:'mixed',phase:ordinary(name)};
  if(/グランプリ.*グランプリシリーズ|クイーンズクライマックス.*シリーズ/i.test(title))return {grade:'unknown',tag:'unknown',phase:'unknown'};
  return {grade:'control',tag:'control',phase:ordinary(name)};
}
const isTop=r=>r.grade==='SG'||r.grade==='PG1'||r.grade==='G1'||r.grade==='G2';
const analogue=stage=>stage==='trial1'||stage==='trial2'||stage==='trial'?'preliminary':stage==='ranking'?'regular':stage;
function empirical(c,p,k){return p.map((x,i)=>(c.v[i]+k*x)/(c.n+k));}
function table(){return new Map();}
function of(map,k){return map.get(k)??newC();}
function add(map,k,i){let t=map.get(k);if(!t){t=newC();map.set(k,t);}t.v[i]++;t.n++;}
function fit(rows,cutoff){
  const g=table(),v=table(),s=table(),grade=table(),gr=table(),evt=table();
  for(const r of rows){
    if(r.day>=cutoff)continue;
    const i=comboIndex.get(r.result);if(i===undefined)continue;
    if(r.grade==='control'){add(g,0,i);add(v,r.jcd,i);add(s,r.phase,i);}
    if(isTop(r)){add(grade,r.grade,i);add(gr,r.grade+'/'+r.phase,i);add(evt,r.tag+'/'+r.phase,i);}
  }
  const gp=empirical(of(g,0),uniform,120);
  const cache=new Map();
  function predict(r){
    const k=[r.jcd,r.grade,r.tag,r.phase].join('/');
    if(!cache.has(k)){
      const venue=empirical(of(v,r.jcd),gp,500);
      const phase=empirical(of(s,analogue(r.phase)),gp,1000);
      const un=venue.map((p,i)=>p*Math.sqrt(phase[i]/gp[i])),z=un.reduce((a,b)=>a+b,0);
      const ordinaryRound=un.map(p=>p/z);
      const gpClass=empirical(of(grade,r.grade),ordinaryRound,1500);
      const gpRound=empirical(of(gr,r.grade+'/'+r.phase),gpClass,450);
      const eventRound=r.tag===r.grade?gpRound:empirical(of(evt,r.tag+'/'+r.phase),gpRound,80);
      cache.set(k,{venue,ordinaryRound,grade:gpClass,gradeRound:gpRound,eventRound});
    }
    return cache.get(k);
  }
  return {predict,ordinaryN:of(g,0).n,majorN:[...grade.values()].reduce((n,d)=>n+d.n,0)};
}
const fresh=()=>({n:0,one:0,band:0,pay:[],models:Object.fromEntries(measureList.map(k=>[k,{hit13:0,nll:0}]))});
function addDesc(s,r){s.n++;s.one+=Number(r.result.startsWith('1-'));s.band+=Number(r.tri_pay>=7000&&r.tri_pay<=30000);s.pay.push(r.tri_pay);}
function addRow(out,r,pred){
  const i=comboIndex.get(r.result);
  const keys=['ALL',r.grade,r.grade+'/'+r.phase];
  if(r.tag!==r.grade)keys.push(r.tag,r.tag+'/'+r.phase);
  const scores=Object.fromEntries(measureList.map(k=>{
    const p=pred[k],yes=p.reduce((a,x,j)=>a+Number(x>p[i]||x===p[i]&&j<i),0)<13;
    return [k,{hit13:Number(yes),nll:-Math.log(p[i])}];
  }));
  for(const k of new Set(keys)){
    const s=out[k]??=fresh();addDesc(s,r);
    for(const [m,score] of Object.entries(scores)){s.models[m].hit13+=score.hit13;s.models[m].nll+=score.nll;}
  }
}
function pack(out){
  return Object.fromEntries(Object.entries(out).map(([k,s])=>{
    const p=[...s.pay].sort((a,b)=>a-b), mid=(p[Math.floor((p.length-1)/2)]+p[Math.floor(p.length/2)])/2;
    return [k,{n:s.n,one:s.one,band:s.band,medianPay:mid,models:Object.fromEntries(Object.entries(s.models).map(([m,v])=>[m,{hit13:v.hit13,logLoss:v.nll/s.n}]))}];
  }));
}
function study(results,metadata,calendar){
  const idx=scheduleIndex(calendar);
  const rows=results.flatMap(r=>comboIndex.has(r.result)&&Number.isFinite(r.tri_pay)&&r.tri_pay>0?[{...r,...classify(r,metadata[dateKey(r)],idx)}]:[]);
  const totals={},gpYears={}, all={}, folds=[];
  for(const r of rows){
    for(const k of new Set([r.grade,r.grade+'/'+r.phase,r.tag,r.tag+'/'+r.phase])){
      const x=totals[k]??=fresh();addDesc(x,r);
    }
    if(r.tag==='GP_MAIN'||r.tag==='GP_SERIES'){
      const key=r.day.slice(0,4)+'/'+r.tag+'/'+r.phase;
      const x=gpYears[key]??=fresh();addDesc(x,r);
    }
  }
  for(const y of [2024,2025,2026]){
    const model=fit(rows,y+'-01-01'),out={};
    for(const r of rows)if(r.day.startsWith(String(y))&&isTop(r)){const p=model.predict(r);addRow(out,r,p);addRow(all,r,p);}
    folds.push({year:y,trainOrdinary:model.ordinaryN,trainMajor:model.majorN,out:pack(out)});
  }
  const desc=o=>Object.fromEntries(Object.entries(pack(o)).map(([k,{models,...v}])=>[k,v]));
  return {n:rows.length,descriptive:desc(totals),gpYears:desc(gpYears),all:pack(all),folds};
}
module.exports={scheduleIndex,classify,study,fit};
if(typeof process!=='undefined'&&require.main===module){
  const fs=require('node:fs');
  const j=p=>JSON.parse(fs.readFileSync(p,'utf8'));
  const rows=j(process.argv[2]).races,meta=j(process.argv[3]),cal=j(process.argv[4]);
  if(process.argv[5]&&process.argv[6]){
    // 2022同場大会は参考集計だけ。全会場の2022年集計とは扱わない。
    for(const r of j(process.argv[5]).races)if(r.jcd===24)rows.push(r);
    Object.assign(meta,j(process.argv[6]));
  }
  console.log(JSON.stringify(study(rows,meta,cal),null,2));
}
