const notice = document.getElementById('scene-end');
let pending = 0;
window.addEventListener('rtvm-scene-completed', () => {
  clearTimeout(pending);
  pending = setTimeout(() => { notice.hidden = false; }, 450);
});
window.addEventListener('rtvm-scene-start', () => {
  clearTimeout(pending);
  notice.hidden = true;
});
function restart() {
  const url = new URL(location.href);
  if (url.searchParams.get('mode') !== 'free' && window.filmRoutes?.size) url.searchParams.delete('world');
  location.assign(url);
}
notice.querySelector('button').addEventListener('click', restart);
