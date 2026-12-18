'use strict';
// Usage: node extend_saved.cjs prior-selected.json stage-classifier.cjs calendar.json out-selected.json K-results.json K-stages.json [...]
const fs = require('node:fs');
const path = require('node:path');
const [prior, classifier, calendar, output, ...pairs] = process.argv.slice(2);
if (!output || !pairs.length || pairs.length % 2) throw Error('Expected result/stage file pairs');
const read = (p) => JSON.parse(fs.readFileSync(p,'utf8'));
const {classify,scheduleIndex} = require(path.resolve(classifier));
const selected = read(prior);
const index = scheduleIndex([...read(calendar), {a:'2022-12-13',b:'2022-12-18',jcd:24,grade:'SG',type:'GP'}]);
for (let i = 0; i < pairs.length; i += 2) {
  const metadata = read(pairs[i+1]);
  for (const r of read(pairs[i]).races) {
    const key = [r.day,r.jcd,r.rno].join('/'), m = metadata[key], stage = classify(r,m,index);
    if (['SG','PG1','G1','G2'].includes(stage.grade)) selected[key] = {...r,...stage,meeting:m[0]};
  }
}
fs.writeFileSync(output, JSON.stringify(selected));
