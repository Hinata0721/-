'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const {normalizeOdds,restProb,frames,replay}=require('./longshot-motion.cjs');
const all=[];
for(let a=1;a<=6;a++)for(let b=1;b<=6;b++)for(let c=1;c<=6;c++)if(new Set([a,b,c]).size===3)all.push([a,b,c].join('-'));
function odds(at,v=140){return {day:'2026-12-07',jcd:1,rno:1,at,odds3t:Object.fromEntries(all.map(c=>[c,c==='1-2-3'?v:800]))}}
const log={day:'2026-12-07',jcd:1,rno:1,at:'2026-12-07T11:52:00+09:00',deadline:'12:00',state:'skip',version:'2.1',model:'main',evidence:{complete:true},shadow:{combos18:all.slice(0,18),probs18:Array(18).fill(.02)},win_probs:[.5,.2,.1,.1,.08,.02]};
const win={day:log.day,jcd:1,rno:1,result:'1-2-3',tri_pay:12000};
test('market and model probabilities both sum to one',()=>{
  for(const d of [normalizeOdds(odds('11:54').odds3t),restProb(log)])assert.ok(Math.abs(Object.values(d).reduce((a,b)=>a+b,0)-1)<1e-12);
  assert.equal(restProb(log)['1-2-3'],.02);
});
test('requires all odds, two distinct snapshots and a usable latest v2.1 skip',()=>{
  assert.equal(frames([win],[log],[odds('11:54')]).out.length,0);
  assert.equal(frames([win],[log],[odds('11:54'),odds('11:50')]).out.length,0);
  assert.equal(frames([win],[log],[odds('11:54'),odds('11:49')]).out.length,1);
  const later={...log,at:'2026-12-07T11:54:00+09:00',state:'bet'};
  assert.equal(frames([win],[log,later],[odds('11:54'),odds('11:49')]).out.length,0);
  const incomplete=odds('11:54');delete incomplete.odds3t['1-2-3'];
  assert.equal(normalizeOdds(incomplete.odds3t),null);
});
test('does not use odds at or after the minute cutoff or later model rows',()=>{
  const a=[odds('11:54'),odds('11:45',170)];
  const later={...log,at:'2026-12-07T11:55:01+09:00',state:'bet'};
  assert.deepEqual(replay([win],[log],a),replay([win],[log,later],[...a,odds('11:55',850),odds('11:59',20)]));
});
test('result and settlement never change candidates; biggest result can be dropped',()=>{
  const a=[odds('11:54'),odds('11:45')];
  const actual=replay([win],[log],a),alt=replay([{...win,result:'1-2-4',tri_pay:1000}],[log],a);
  for(const [i,b] of actual.methods.entries())for(const k of ['market','static','flow']){
    assert.equal(b.stats[k].trace[0].c,alt.methods[i].stats[k].trace[0].c);
  }
  assert.equal(actual.methods[0].stats.flow.high,1);
  assert.equal(actual.methods[0].stats.flow.roiNoBiggest,null);
  assert.equal(alt.methods[0].stats.flow.hit,0);
});
