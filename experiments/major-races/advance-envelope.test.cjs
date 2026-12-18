'use strict';
const assert=require('node:assert/strict');
const {test}=require('node:test');
const {envelope}=require('./advance-envelope.cjs');
const heat=['a','b','c','d','e','f'];
test('even a win cannot overcome a confirmed points margin',()=>{
  const r=envelope({heats:[heat],points:{a:100,b:0,c:0,d:0,e:0,f:0},pointsByFinish:[6,5,4,3,2,1],advance:1});
  assert.equal(r.byRacer.a[5].classification,'certain_on_points');
  assert.equal(r.byRacer.b[0].classification,'cannot_qualify_on_points');
});
test('ties are not claimed as guaranteed and the other heat is included',()=>{
  const g=['g','h','i','j','k','l'];
  const points=Object.fromEntries([...heat,...g].map(x=>[x,0]));
  const r=envelope({heats:[heat,g],points,pointsByFinish:[6,5,4,3,2,1],advance:1});
  assert.equal(r.byRacer.a[0].classification,'depends_on_other_results_or_tiebreak');
  assert.equal(r.byRacer.a[1].classification,'cannot_qualify_on_points');
});
test('missing confirmed entries are rejected',()=>{
  assert.throws(()=>envelope({heats:[heat],points:{a:0},pointsByFinish:[6,5,4,3,2,1],advance:1}),/standings/);
});
