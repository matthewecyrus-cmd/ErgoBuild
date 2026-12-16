import {describe,it,expect} from 'vitest';
import {mergeSessionChanges} from '../session-store';
import {workspaceDefaults} from '../workspace-settings';
import type {SessionRecord} from '../ergo-engine';
const record=(id:string,taskName:string)=>({id,taskName} as SessionRecord);
describe('durable record updates',()=>{
 it('preserves unrelated records written by another window',()=>{expect(mergeSessionChanges([record('a','old'),record('b','other window')],[record('a','edited')],[])).toEqual([record('a','edited'),record('b','other window')]);});
 it('only deletes explicit identifiers and appends new records',()=>{expect(mergeSessionChanges([record('a','old'),record('b','other')],[record('c','new')],['a']).map(r=>r.id)).toEqual(['c','b']);});
 it('uses only active defaults',()=>{expect(workspaceDefaults({organization:'Plant',site:'Bay 1',defaultAssessorId:'1',assessors:[{id:'1',name:'A',title:'',email:'a@b.test',active:false}]})).toEqual({assessor:'',location:'Plant — Bay 1'});});
});
