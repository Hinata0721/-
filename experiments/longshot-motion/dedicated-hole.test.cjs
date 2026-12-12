'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const {fit,risk,compareHistory}=require('./historical-priors.cjs');
const {candidateModel,frames,scenarios}=require('./dedicated-hole.cjs');
const all=[];
for(let a=1;a<=6;a++)for(let b=1;b<=6;b++)for(let c=1;c<=6;c++)if(new Set([a,b,c]).size===3)all.push([a,b,c].join('-'));
function h(jcd,tri_pay,result='1-2-3',day='2025-01-01',wind=2){return {jcd,tri_pay,result,day,wind}}
const rows=[...Array.from({length:80},()=>h(1,10000,'4-1-3')),...Array.from({length:80},()=>h(2,2000))];
const log={day:'2026-12-06',jcd:1,rno:1,at:'2026-12-06T11:52:00+09:00',deadline:'12:00',state:'skip',version:'2.1',model:'main',evidence:{complete:true},shadow:{combos18:all.slice(0,18),probs18:Array(18).fill(.02)},win_probs:[.5,.2,.1,.1,.08,.02],wx:{wind:2}};
const win={day:log.day,jcd:1,rno:1,result:'1-2-3',tri_pay:11000};
function make(at){return {day:log.day,jcd:1,rno:1,at,odds3t:Object.fromEntries(all.map((c,i)=>[c,[70,300,69.9,300.1][i]??55]))}}
test('past only, with shrunk site risks',()=>{
  const a=fit(rows,'2026-12-04'),b=fit([...rows,h(1,10000,'4-1-3','2026-12-04'),h(2,10000,'4-1-3','2026-12-06')],'2026-12-04');
  assert.deepEqual(a,b);
  assert.ok(risk(a,1,2,'venue')>risk(a,2,2,'venue'));
  assert.ok(risk(a,1,2,'venue')<1&&risk(a,2,2,'venue')>0);
});
test('filters numeric band inclusively and does not fill unused slots',()=>{
  const a=fit(rows,'2026-12-04'),book=make('11:54').odds3t;
  const m=candidateModel(log,book,a);
  assert.deepEqual(m.predictions.map(p=>p.o),[70,300]);
  assert.ok(m.predictions.every(p=>Number.isFinite(p.dedicatedWind)));
  const report=scenarios(frames([win],[log],[make('11:54')],a),'2026-12-06');
  assert.equal(report.full.dedicatedVenue.slots,2);
});
test('after-cutoff odds and outcome labels cannot change candidates',()=>{
  const a=fit(rows,'2026-12-04'),base=make('11:54'),late=make('11:59');
  late.odds3t[all[0]]=900;
  const x=frames([win],[log],[base],a),y=frames([{...win,tri_pay:1000}],[log],[base,late],a);
  assert.deepEqual(x[0].model.predictions,y[0].model.predictions);
  assert.equal(scenarios(x,'2026-12-06').full.market.high,1);
  assert.equal(scenarios(y,'2026-12-06').full.market.high,0);
});
test('historical timeline sorts likelihood correctly',()=>{
  const a=fit(rows,'2026-12-04');
  const testRows=[h(1,10000,'4-1-3','2026-12-06'),h(2,2000,'1-2-3','2026-12-06')];
  const report=compareHistory(testRows,'2026-12-06','2026-12-07',a);
  assert.equal(report.stats.venue.auc,1);
  assert.equal(report.stats.global.auc,.5);
});
