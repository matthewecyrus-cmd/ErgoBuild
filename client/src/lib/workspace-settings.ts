/** Local workspace defaults; never modifies published scoring thresholds. */
export type Assessor={id:string;name:string;title:string;email:string;active:boolean};
export type Workspace={organization:string;site:string;assessors:Assessor[];defaultAssessorId:string};
const KEY='ergokit_workspace_v1';
export const EMPTY_WORKSPACE:Workspace={organization:'',site:'',assessors:[],defaultAssessorId:''};
export function loadWorkspace():Workspace{
 try{const v=JSON.parse(localStorage.getItem(KEY)??'null');if(!v||typeof v.organization!=='string'||typeof v.site!=='string'||!Array.isArray(v.assessors))return {...EMPTY_WORKSPACE,assessors:[]};return {organization:v.organization,site:v.site,assessors:v.assessors.filter((a:Assessor)=>typeof a?.id==='string'&&typeof a.name==='string'&&typeof a.email==='string'&&typeof a.title==='string'&&typeof a.active==='boolean'),defaultAssessorId:typeof v.defaultAssessorId==='string'?v.defaultAssessorId:''};}catch{return {...EMPTY_WORKSPACE,assessors:[]};}
}
export function saveWorkspace(value:Workspace){localStorage.setItem(KEY,JSON.stringify(value));}
export function workspaceDefaults(w=loadWorkspace()){return {assessor:w.assessors.find(a=>a.id===w.defaultAssessorId&&a.active)?.name??'',location:[w.organization,w.site].filter(Boolean).join(' — ')};}
