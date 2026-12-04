(() => {
  const selector = 'iframe[src*="assets/shared_coding_agent/"]';

  function observeFrame(frame) {
    let observedDocument;
    let observer;

    function attach() {
      const doc = frame.contentDocument;
      // A lazy iframe starts with an empty document before its widget loads.
      if (!doc?.body || doc.URL === "about:blank" || doc === observedDocument) return;

      observer?.disconnect();
      observedDocument = doc;
      const body = doc.body;
      // Contain the first and last child's margins in the measured box.
      body.style.display = "flow-root";

      function fit() {
        if (doc !== observedDocument || frame.clientWidth === 0) return;
        const styles = doc.defaultView.getComputedStyle(body);
        const margins = (parseFloat(styles.marginTop) || 0) + (parseFloat(styles.marginBottom) || 0);
        const height = `${Math.ceil(body.getBoundingClientRect().height + margins) + 2}px`;
        if (frame.style.height !== height) frame.style.height = height;
        frame.setAttribute("scrolling", "no");
      }

      observer = new ResizeObserver(() => requestAnimationFrame(fit));
      observer.observe(body, { box: "border-box" });
      fit();
    }

    frame.addEventListener("load", attach);
    if (frame.contentDocument?.readyState === "complete") attach();
  }

  document.querySelectorAll(selector).forEach(observeFrame);
})();
