// The landing page's install selector: platform x GPU driver -> the pip command, with a copy button.
(function () {
  var COPY = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path fill="currentColor" d="M19 21H8V7h11m0-2H8a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2m-3-4H4a2 2 0 0 0-2 2v14h2V3h12V1Z"/></svg>';
  var DONE = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path fill="currentColor" d="M21 7 9 19l-5.5-5.5 1.41-1.41L9 16.17 19.59 5.59 21 7Z"/></svg>';

  function setup(root) {
    if (!root || root.dataset.ready) return;
    root.dataset.ready = "1";
    var state = { os: "linux", gpu: "cu13" };
    var out = root.querySelector(".fb-install-cmd code");

    function command() {
      var gpu = state.os === "macos" ? "none" : state.gpu;
      return "python -m pip install --find-links=./dist " + (gpu === "none" ? "forebay" : '"forebay[' + gpu + ']"');
    }

    function render() {
      root.querySelectorAll("button[data-key]").forEach(function (b) {
        var off = b.dataset.key === "gpu" && state.os === "macos" && b.dataset.value !== "none";
        var on = b.dataset.key === "gpu" && state.os === "macos" ? b.dataset.value === "none"
                                                                 : state[b.dataset.key] === b.dataset.value;
        b.classList.toggle("fb-on", on);
        b.setAttribute("aria-pressed", String(on));
        b.disabled = off;
      });
      out.textContent = command();
    }

    root.addEventListener("click", function (e) {
      var b = e.target.closest("button[data-key]");
      if (b && !b.disabled) {
        state[b.dataset.key] = b.dataset.value;
        render();
      }
      var c = e.target.closest(".fb-install-copy");
      if (c) {
        navigator.clipboard.writeText(command()).then(function () {
          c.innerHTML = DONE;
          c.classList.add("fb-copied");
          setTimeout(function () { c.innerHTML = COPY; c.classList.remove("fb-copied"); }, 1500);
        });
      }
    });
    render();
  }

  function init() { document.querySelectorAll(".fb-install").forEach(setup); }
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
