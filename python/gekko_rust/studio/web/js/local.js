// The local app's server (gekko_rust/studio/server.py). Its address carries a secret after the #, which
// every request has to show. Without one, this is the plain page, and `local` is false.
const KEY = 'gekko-studio-token';

let token = new URLSearchParams(location.hash.slice(1)).get('token');
try {
  if (token) sessionStorage.setItem(KEY, token); // for a reload of the page
  else token = sessionStorage.getItem(KEY);
} catch {
  // No storage: reloading needs the full address again.
}
if (location.hash.includes('token=')) history.replaceState(null, '', location.pathname);

export const local = Boolean(token);

async function request(path, options = {}) {
  let r;
  try {
    r = await fetch(path, { ...options, headers: { 'X-Studio-Token': token } });
  } catch {
    throw new Error('The studio is not running any more. Start it again in the terminal.');
  }
  const text = await r.text();
  if (r.ok) return text;
  let error;
  try {
    ({ error } = JSON.parse(text));
  } catch {
    // Not from the studio's own code.
  }
  throw new Error(error ?? `The studio answered ${r.status}.`);
}

export const api = {
  text: (path) => request(path),
  post: async (action, data = {}) => JSON.parse(await request(`api/${action}`, { method: 'POST', body: JSON.stringify(data) })),
};
