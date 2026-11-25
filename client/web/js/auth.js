let registering = false;
const form = document.getElementById('authForm');
const error = document.getElementById('authError');
document.getElementById('toggle').onclick = () => {
  registering = !registering;
  document.getElementById('authTitle').textContent = registering ? '创建学习账号' : '登录学习工作台';
  document.getElementById('submit').textContent = registering ? '注册并登录' : '登录';
  document.getElementById('toggle').textContent = registering ? '已有账号，去登录' : '创建账号';
  form.password.autocomplete = registering ? 'new-password' : 'current-password';
  form.password.minLength = registering ? 8 : 1;
  error.textContent = registering ? '用户名为 3–32 位字母、数字或下划线，密码至少 8 位' : '';
};
form.onsubmit = async (event) => {
  event.preventDefault();
  const submit = document.getElementById('submit');
  submit.disabled = true;
  error.textContent = '';
  try {
    const response = await fetch('/api/auth/' + (registering ? 'register' : 'login'), {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({username: form.username.value, password: form.password.value}),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    location.replace('/');
  } catch (err) {
    error.textContent = err.message;
  } finally {
    submit.disabled = false;
  }
};
