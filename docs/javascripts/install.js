// The landing page's install selector: platform x GPU driver x installer -> the install command.
(function () {
  function setup(root) {
    if (!root || root.dataset.ready) return;
    root.dataset.ready = "1";
    var state = { os: "linux", gpu: "cu13", tool: "pip" };
    var out = root.querySelector(".fb-install-cmd code");
    var note = root.querySelector(".fb-install-note");

    function command() {
      if (state.tool === "source") {
        return "git clone https://github.com/patricksnape/forebay\ncd forebay\npip install ./python";
      }
      var gpu = state.os === "macos" ? "none" : state.gpu;
      var pkg = gpu === "none" ? "forebay" : '"forebay[' + gpu + ']"';
      return (state.tool === "uv" ? "uv pip install " : "pip install ") + pkg;
    }

    function render() {
      root.querySelectorAll("button[data-key]").forEach(function (b) {
        var on = state[b.dataset.key] === b.dataset.value;
        var off = b.dataset.key === "gpu" && state.os === "macos" && b.dataset.value !== "none";
        b.classList.toggle("fb-on", on && !off);
        b.disabled = off;
      });
      if (state.os === "macos") {
        root.querySelector('button[data-key="gpu"][data-value="none"]').classList.add("fb-on");
      }
      out.textContent = command();
      var notes = [];
      if (state.os === "macos") notes.push("macOS has no NVIDIA driver: forebay runs its CPU paths.");
      else if (state.gpu === "none") notes.push("Without an NVIDIA driver forebay runs its CPU paths; a GPU later needs no reinstall.");
      else notes.push("The extra adds NVIDIA's nvJPEG and nvCOMP for that driver; the driver itself is all CUDA needs.");
      if (state.os === "windows") notes.push("Windows wheels arrive with the first release.");
      if (state.tool === "source") notes.push("Source builds need Rust, protoc, FFmpeg and libjpeg-turbo: see Install.");
      note.textContent = notes.join(" ");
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
          c.textContent = "Copied";
          setTimeout(function () { c.textContent = "Copy"; }, 1500);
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
