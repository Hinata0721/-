'use strict';
// Exact last-round qualification envelope. Source supplies the official,
 // already penalty-adjusted points, the confirmed heats and points table.
function permutations(xs){
  if(!xs.length)return [[]];
  return xs.flatMap((x,i)=>permutations(xs.filter((_,j)=>j!==i)).map(y=>[x,...y]));
}
function envelope({points,heats,pointsByFinish,advance}){
  if(!Array.isArray(pointsByFinish)||pointsByFinish.length!==6||pointsByFinish.some((x,i)=>!Number.isFinite(x)||(i&&x>pointsByFinish[i-1])))
    throw Error('Supply the official six-place scoring table.');
  if(!Array.isArray(heats)||!heats.length||heats.length>3||!heats.every(h=>Array.isArray(h)&&h.length===6))
    throw Error('Use confirmed heats of the last round only (six racers per heat).');
  const roster=heats.flat();
  if(new Set(roster).size!==roster.length||Object.keys(points).length!==roster.length||!roster.every(id=>Object.hasOwn(points,id)&&Number.isFinite(points[id])))
    throw Error('Official standings need one points total per confirmed racer.');
  if(!Number.isInteger(advance)||advance<1||advance>roster.length)throw Error('Invalid qualification capacity.');
  const orders=heats.map(permutations);
  const byRacer=Object.create(null);
  for(let h=0;h<heats.length;h++)for(const id of heats[h]){
    byRacer[id]=pointsByFinish.map((value,pos)=>{
      const at=points[id]+value;let bestHigher=0,worstNotBelow=0;
      for(let j=0;j<orders.length;j++){
        let mn=Infinity,mx=0;
        for(const order of orders[j]){
          if(j===h&&order[pos]!==id)continue;
          let upper=0,notBelow=0;
          for(let i=0;i<6;i++){
            const who=order[i];if(who===id)continue;
            const p=points[who]+pointsByFinish[i];
            if(p>at)upper++;if(p>=at)notBelow++;
          }
          mn=Math.min(mn,upper);mx=Math.max(mx,notBelow);
        }
        bestHigher+=mn;worstNotBelow+=mx;
      }
      return {finish:pos+1,points:at,classification:bestHigher>=advance?'cannot_qualify_on_points':
        worstNotBelow<advance?'certain_on_points':'depends_on_other_results_or_tiebreak'};
    });
  }
  return {advance,byRacer,scope:'last round only; no future penalties, withdrawals, or tie rules assumed'};
}
module.exports={envelope};
if(typeof process!=='undefined'&&require.main===module){
  const fs=require('node:fs');
  console.log(JSON.stringify(envelope(JSON.parse(fs.readFileSync(process.argv[2],'utf8'))),null,2));
}
