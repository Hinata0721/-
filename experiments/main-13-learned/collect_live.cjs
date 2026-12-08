'use strict';
// Reuse the PR #25 cutoff selector, not its scoring or model.
const fs=require('node:fs'),path=require('node:path');
const [selector,manifest,out,version="2.1"]=process.argv.slice(2);
if(!out)throw Error('Usage: node collect_live.cjs SELECTOR PATHS_JSON OUTPUT_JSON');
const {strictDay}=require(path.resolve(selector));
const parse=s=>s.trim().split('\n').filter(Boolean).map(JSON.parse);
const data=[];
for(const [d,files] of Object.entries(JSON.parse(fs.readFileSync(manifest)))){
 const [log,odds,results]=files.map(f=>fs.readFileSync(f,'utf8'));
 for(const r of strictDay(d,parse(log),parse(odds),JSON.parse(results)))
  if(r.version===version)data.push(r);
}
fs.writeFileSync(out,JSON.stringify(data)+'\n');
