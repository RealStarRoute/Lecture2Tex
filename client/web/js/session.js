const originalFetch = window.fetch.bind(window);
window.fetch = async (...args) => {
  const response = await originalFetch(...args);
  if (response.status === 401 && new URL(response.url).origin === location.origin) location.replace('/login');
  return response;
};
fetch('/api/auth/me').then(r => r.json()).then(user => {
  const acc = document.getElementById('accountName');
  if (acc) {
    const isLocal = Boolean(user.local_client);
    acc.textContent = isLocal ? '' : (user.username || '');
    acc.hidden = isLocal || !user.username;
  }
  const logoutBtn = document.getElementById('logoutButton');
  if (logoutBtn) logoutBtn.hidden = Boolean(user.local_client);
});
document.getElementById('logoutButton').onclick = async () => {
  const response = await fetch('/api/auth/logout', {method: 'POST'});
  if (response.ok) location.replace('/login');
};
