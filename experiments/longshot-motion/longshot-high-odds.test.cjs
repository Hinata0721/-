'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const {evaluate}=require('./longshot-high-odds.cjs');
const all=[];
for(let a=1;a<=6;a++)for(let b=1;b<=6;b++)for(let c=1;c<=6;c++)if(new Set([a,b,c]).size===3)all.push([a,b,c].join('-'));
const log={day:'2026-12-07',jcd:1,rno:1,at:'2026-12-07T11:52:00+09:00',deadline:'12:00',state:'skip',version:'2.1',model:'main',evidence:{complete:true},shadow:{combos18:all.slice(0,18),probs18:Array(18).fill(.02)},win_probs:[.5,.2,.1,.1,.08,.02]};
const make=(at,first=600)=>({day:log.day,jcd:1,rno:1,at,odds3t:Object.fromEntries(all.map(c=>[c,c==='1-2-3'?first:55]))});
const win={day:log.day,jcd:1,rno:1,result:'1-2-3',tri_pay:60200};
test('strict 600 floor never fills an empty band with a low-odds pick',()=>{
  const r=evaluate([win],[log],[make('11:54',599.9)]);
  assert.equal(r.outcomes.candidateRaces,0);
  assert.equal(r.outcomes.finalHigh,1);
  for(const x of Object.values(r.ranking))assert.equal(x.n,0);
});
test('a valid single snapshot is enough; all rankings honor the same floor',()=>{
  const r=evaluate([win],[log],[make('11:54')]);
  assert.equal(r.outcomes.correctInBand,1);
  assert.equal(r.outcomes.correctInBandAndFinalHigh,1);
  for(const [m,x] of Object.entries(r.ranking)){assert.equal(x.hit,1);assert.equal(x.high,1);assert.equal(r.detail[0].picks[m].odds,600)}
});
test('late odds cannot affect the cutoff and final payout is never used to pick',()=>{
  const a=evaluate([win],[log],[make('11:54')]), b=evaluate([win],[log],[make('11:54'),make('11:55',599),make('12:01',599)]);
  assert.deepEqual(a,b);
  const low=evaluate([{...win,tri_pay:15000}],[log],[make('11:54')]);
  assert.deepEqual(a.detail[0].picks,low.detail[0].picks);
  assert.equal(low.outcomes.correctInBand,1);
  assert.equal(low.outcomes.correctInBandAndFinalHigh,0);
  assert.equal(low.ranking.model.hit,1);
  assert.equal(low.ranking.model.high,0);
});
test('recommended and skip populations are independent',()=>{
  const bet={...log,state:'bet'};
  assert.equal(evaluate([win],[bet],[make('11:54')]).outcomes.eligible,0);
  assert.equal(evaluate([win],[bet],[make('11:54')],5,600,'bet').outcomes.eligible,1);
});

test('70 and 300 are inclusive; outside values cannot be picked',()=>{
  for(const odds of [70,300]){
    const o=make('11:54',odds);
    for(const x of Object.values(evaluate([win],[log],[o],5,70,'skip',300).ranking))assert.equal(x.hit,1);
  }
  for(const odds of [69.9,300.1]){
    const o=make('11:54',odds);
    assert.equal(evaluate([win],[log],[o],5,70,'skip',300).outcomes.candidateRaces,0);
  }
});
test('a larger realized payout does not disqualify a candidate in the prespecified band',()=>{
  const o=make('11:54',150);
  assert.equal(evaluate([{...win,tri_pay:35000}],[log],[o],5,70,'skip',300).ranking.model.high,1);
  assert.equal(evaluate([{...win,tri_pay:6500}],[log],[o],5,70,'skip',300).ranking.model.high,0);
});
