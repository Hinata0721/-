'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const {chooseDay,settleDay,aggregate}=require('./prospective-shadow.cjs');
const {fit}=require('./historical-priors.cjs');
const bank=fit([{day:'2026-12-01',jcd:1,rno:1,wind:1,result:'1-2-3',tri_pay:8000}],'2026-12-04');
const day='2026-12-06';
const all=[];
for(let a=1;a<=6;a++)for(let b=1;b<=6;b++)for(let c=1;c<=6;c++)if(new Set([a,b,c]).size===3)all.push([a,b,c].join('-'));
const log={day,jcd:1,rno:1,at:day+'T11:52:00+09:00',deadline:'12:00',state:'skip',version:'2.1',model:'main',evidence:{complete:true},shadow:{combos18:all.slice(0,18),probs18:Array(18).fill(.02)},win_probs:[.5,.2,.1,.1,.08,.02],wx:{wind:2}};
const odds={day,at:'11:54',jcd:1,rno:1,odds3t:Object.fromEntries(all.map((s,i)=>[s,i<2?[70,300][i]:50]))};
test('locks picks before results; strict band and no backfill',()=>{
  const base=chooseDay(day,[log],[odds],bank);
  const after={...odds,at:'11:57',odds3t:Object.fromEntries(all.map(s=>[s,90]))};
  assert.deepEqual(base,chooseDay(day,[log],[odds,after],bank));
  assert.equal(base.picks[0].n,2);
  assert.equal(settleDay(base,{}).pending.length,1);
  assert.equal(settleDay(base,{'1-1':{tri:'1-2-3',tri_pay:8000}}).settled[0].winnerFirst,8000);
});
test('raw one-hit advantage can fail after the same decisive race is removed',()=>{
  const a=aggregate([{day,selected:2,pending:[],settled:[
    {key:'1-1',n:5,market:0,winnerFirst:8000},{key:'1-2',n:5,market:0,winnerFirst:0}
  ]}]);
  assert.equal(a.winnerFirst.high,1);assert.equal(a.sharedCut.winnerFirst,0);assert.equal(a.passes,false);
});
test('different model versions are not silently mixed',()=>{
  const d=chooseDay(day,[{...log,version:'2.2'}],[odds],bank);
  assert.equal(d.picks.length,0);assert.equal(d.incompatibleVersion,1);
});
