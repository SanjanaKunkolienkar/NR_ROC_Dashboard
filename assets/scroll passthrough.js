// Let mouse-wheel events on Plotly 3D plots scroll the page instead of being
// swallowed by the plot. We intercept `wheel` in the capture phase and stop
// Plotly's listener from running. The user can still rotate (drag) and pan.
//
// To re-enable scroll-zoom on a specific plot, give its container the class
// `allow-scroll-zoom` and this script will leave it alone.

(function () {
  function attach() {
    const plots = document.querySelectorAll('.js-plotly-plot');
    plots.forEach(function (plot) {
      if (plot.dataset.wheelPatched) return;
      if (plot.closest('.allow-scroll-zoom')) return;

      plot.addEventListener(
        'wheel',
        function (e) {
          // Stop Plotly's internal handler, let the browser scroll normally.
          e.stopPropagation();
        },
        { capture: true, passive: true }
      );

      plot.dataset.wheelPatched = '1';
    });
  }

  // Run once the DOM is ready, then again whenever Dash re-renders graphs.
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', attach);
  } else {
    attach();
  }

  // Dash often swaps graph nodes in/out — re-attach on any DOM mutation.
  const observer = new MutationObserver(function () {
    attach();
  });
  observer.observe(document.body, { childList: true, subtree: true });
})();
