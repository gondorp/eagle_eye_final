(function () {
  var t = localStorage.getItem('app-theme') || 'light';
  document.documentElement.setAttribute('data-theme', t);
})();
