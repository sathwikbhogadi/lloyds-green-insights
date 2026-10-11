const base = ((import.meta as unknown as {env:Record<string,string>}).env.VITE_API_URL || '/api').replace(/\/$/, '');

export async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const timeout = AbortSignal.timeout(path.includes('use_llm=true') ? 95000 : 30000);
  let response: Response;
  try { response = await fetch(base + path, { signal: signal ? AbortSignal.any([signal, timeout]) : timeout }); }
  catch (error) {
    if (signal?.aborted) throw error;
    throw new Error(timeout.aborted ? 'The request took too long. Please retry or turn off AI wording.' : 'Cannot connect to the API. Check that the backend is running, then retry.');
  }
  if (!response.ok) {
    if (response.status === 404) throw new Error(path.startsWith('/customers/') ? 'This customer profile could not be found. Check your selection and try again.' : 'This feature is unavailable on the running backend. Restart the backend to load the latest changes.');
    if (response.status === 503) throw new Error('The backend is not ready. Build the data and model artifacts, then retry.');
    throw new Error(`Could not load this information (HTTP ${response.status}). Please retry.`);
  }
  try { return await response.json() as T; }
  catch { throw new Error('The API returned an unreadable response. Check the backend connection.'); }
}
