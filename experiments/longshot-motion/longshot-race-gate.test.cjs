'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const {validate,summarize,compareMain}=require('./longshot-race-gate.cjs');

function row(day,i,rank=5){
  const top5=Array.from({length:5},(_,j)=>({combo:String(j),odds:70+j}));
  return {key:day+'/1/'+i,signal:{marketMass:.1+i*.01,modelMass:.2+(i%3)*.02,marketFav:.5+i*.005,modelFav:.7,wind:i%5,bestWinnerFirst:.01+i*.001},baseRank:0,
    eligibleCount:8,actualInBand:i%2===0,actualHigh:true,actualPay:9000,picks:{market:{top5,rank},winnerFirst:{top5,rank}}};
}
test('all five slots count and rank six is not a hit',()=>{
  const r=summarize([row('2026-12-05',1,5),row('2026-12-05',2,6)],'winnerFirst');
  assert.equal(r.n,2);assert.equal(r.slots,10);assert.equal(r.hit,1);assert.equal(r.high,1);
  assert.equal(r.virtualReturn,900);assert.equal(r.withoutBiggest,0);
});
test('changing held-out outcomes cannot change gates',()=>{
  const a=Array.from({length:20},(_,i)=>row('2026-12-04',i));
  const b=Array.from({length:15},(_,i)=>row('2026-12-05',i));
  const x=validate([...a,...b],'2026-12-05'),y=validate([...a,...b.map(r=>({...r,actualInBand:!r.actualInBand,actualPay:60000}))],'2026-12-05');
  for(const k of Object.keys(x.gates)){
    assert.equal(x.gates[k].cutoff,y.gates[k].cutoff);
    assert.deepEqual(x.gates[k].gateKeys,y.gates[k].gateKeys);
  }
});
test('existing eight picks are kept and a high-odds hole counts only in the top five',()=>{
  const keep={...row('2026-12-05',1,0),baseRank:2};
  const old={...row('2026-12-05',2,6),baseRank:9,originalHole:true};
  const add=row('2026-12-05',3,5);
  const d=compareMain([keep,old,add]);
  assert.equal(d.kept8,1);assert.equal(d.old13,2);assert.equal(d.new13.winnerFirst,2);
});
