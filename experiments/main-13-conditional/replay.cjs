'use strict';
const fs=require('node:fs');
const {triples,id,train,conditional,card,history}=require('./conditional.cjs');
const clean=s=>s.replaceAll('-','');
const dateOk=s=>/^\d{4}-\d{2}-\d{2}$/.test(s);
const readLines=s=>s.trim().split('\n').filter(Boolean).map(JSON.parse);
const k=r=>Number(r.jcd)+'-'+Number(r.rno);
const elite=/^(SG|PG1|G1|G2)$/i;
const methods={positional:{market:0,correction:0},condition:{market:0,correction:1},condition_market25:{market:.25,correction:1},condition_market50:{market:.5,correction:1},condition_market75:{market:.75,correction:1},market:{market:1,correction:1,firstWeight:1}};
function strictDay(day,log,odds,results){
 const minute=s=>/^\d\d:\d\d$/.test(s)?Date.parse(day+'T'+s+':00+09:00'):NaN;
 const by=new Map(),last=new Map();
 for(const o of odds){
  if(o.day!==day||!Number.isFinite(minute(o.at)))continue;
  const p=triples.map(c=>Number(o.odds3t?.[c.split('').join('-')]));
  if(!p.every(v=>Number.isFinite(v)&&v>0))continue;
  if(!by.has(k(o)))by.set(k(o),[]);
  by.get(k(o)).push({at:minute(o.at),p});
 }
 for(const r of log){
  const key=k(r),t=Date.parse(r.at),cut=minute(r.deadline)-300000,delta=cut-t;
  if(r.day!==day||elite.test(r.grade??'')||r.model!=='main'||!['2.1','2.2'].includes(r.version)||
     !r.evidence?.complete||r.evidence.ex_n!==6||!(delta>=0&&delta<=900000)||t<=(last.get(key)?.t??0)||
     !Array.isArray(r.combos)||r.combos.length!==13||new Set(r.combos).size!==13||!r.combos.every(c=>id.has(clean(c)))||
     !Array.isArray(r.win_probs)||r.win_probs.length!==6||!r.win_probs.every(x=>Number.isFinite(x)&&x>0))continue;
  const o=(by.get(key)??[]).filter(o=>o.at<cut&&cut-o.at<=900000).sort((x,y)=>y.at-x.at)[0],y=results[key];
  if(!o||!y||typeof y.tri!=='string'||!id.has(clean(y.tri))||!Number.isFinite(y.tri_pay)||y.tri_pay<=0)continue;
  last.set(key,{day,key,t,cut,grade:r.grade??null,jcd:r.jcd,version:r.version,state:r.state,
     win_probs:r.win_probs,odds:o.p,site:r.combos,result:y.tri,tri_pay:y.tri_pay});
 }
 return [...last.values()];
}
function score(model,rows){
 return rows.map(r=>{
  const states={site:r.site,market:card(r.odds.map(o=>1/o).map((x,_,a)=>x/a.reduce((s,v)=>s+v,0))).combos};
  for(const [k,v] of Object.entries(methods))if(k!=='market')states[k]=card(conditional(model,r,v)).combos;
  return {day:r.day,state:r.state,cut:r.cut,version:r.version,pay:r.tri_pay,
          hit:Object.fromEntries(Object.entries(states).map(([n,c])=>[n,c.includes(r.result)]))};
 });
}
function compare(rows){
 if(!rows.length)return null;
 const max=[...rows].filter(r=>Object.values(r.hit).includes(true)).sort((a,b)=>b.pay-a.pay)[0];
 const metric=(r,k)=>r.hit[k]?r.pay:0;
 return Object.fromEntries(Object.keys(rows[0].hit).map(k=>{
  const hit=rows.filter(r=>r.hit[k]).length,pay=rows.reduce((a,r)=>a+metric(r,k),0);
  return [k,{n:rows.length,hit,hitRate:100*hit/rows.length,roi:100*pay/(1300*rows.length),
       roiTrim:max&&rows.length>1?100*(pay-metric(max,k))/(1300*(rows.length-1)):null}];
 }));
}
function stat(r){return {all:compare(r),recommended:compare(r.filter(x=>x.state==='bet')),skip:compare(r.filter(x=>x.state!=='bet'))};}
function live(rows,files){
 const model=train(rows,'2026-12-04');
 const compact=Object.entries(files).flatMap(([day,[l,o,y]])=>strictDay(day,readLines(l),readLines(o),JSON.parse(y)));
 const s=score(model,compact);
 const seen=s.filter(r=>r.version==='2.1'&&r.cut<=Date.parse('2026-12-08T18:03:27+09:00'));
 const forward=s.filter(r=>r.version==='2.1'&&r.cut>Date.parse('2026-12-08T18:03:27+09:00'));
 return {nTrain:model.n,daily:Object.fromEntries([...new Set(s.map(r=>r.day))].map(d=>[d,stat(s.filter(x=>x.day===d))])),seen:stat(seen),forward:stat(forward)};
}
if(require.main===module){
 const [archive,latest,manifest,output]=process.argv.slice(2);if(!output)throw Error('Usage: node replay.cjs historical-results.json latest-date local-file-manifest.json results.json');
 if(!dateOk(latest))throw Error('Expected ISO date');
 const rows=JSON.parse(fs.readFileSync(archive)).races;
 const out={historical:history(rows.filter(r=>r.day<=latest),latest)};
 const files=Object.fromEntries(Object.entries(JSON.parse(fs.readFileSync(manifest))).map(([d,p])=>[d,p.map(x=>fs.readFileSync(x,'utf8'))]));
 out.live=live(rows,files);
 fs.writeFileSync(output,JSON.stringify(out,null,2)+'\n');
}
module.exports={strictDay,score,stat,live};
