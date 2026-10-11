import {useEffect,useState} from 'react';
export function useLoad<T>(key:string, loader:(signal:AbortSignal)=>Promise<T>) {
  const [state,set]=useState<{key:string;data?:T;error?:string;loading:boolean}>({key,loading:true});
  useEffect(()=>{const c=new AbortController();set({key,loading:true});loader(c.signal).then(data=>{if(!c.signal.aborted)set({key,data,loading:false});}).catch(e=>{if(!c.signal.aborted)set({key,error:e instanceof Error?e.message:'Could not load data.',loading:false});});return()=>c.abort();},[key]); // The key includes every loader input.
  return state.key===key?state:{key,loading:true,data:undefined,error:undefined};
}
