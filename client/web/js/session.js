const originalFetch = window.fetch.bind(window);
window.fetch = async (...args) => {
  const response = await originalFetch(...args);
  if (response.status === 401 && new URL(response.url).origin === location.origin) location.replace('/login');
  return response;
};
fetch('/api/auth/me').then(r => r.json()).then(user => {
  document.getElementById('accountName').textContent = user.local_client ? '本地模式' : (user.username || '');
  document.getElementById('logoutButton').hidden = Boolean(user.local_client);
});
document.getElementById('logoutButton').onclick = async () => {
  const response = await fetch('/api/auth/logout', {method: 'POST'});
  if (response.ok) location.replace('/login');
};
