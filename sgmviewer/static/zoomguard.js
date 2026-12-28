"use strict";

// Trackpad scroll vs. plot zoom (macOS-friendly).
//
// Plotly's scrollZoom and the map canvas's wheel handler call
// preventDefault() on every wheel event, so a MacBook user who scrolls
// the page with two fingers zooms the plots instead of moving the page.
// This guard runs in the capture phase on window - the first stop for
// every wheel event - and stops PLAIN wheel events before they reach
// the zoom handlers. The browser's default action (page scrolling) is
// untouched because nothing here calls preventDefault.
//
// Zoom stays available with a modifier: on a Mac trackpad the pinch
// gesture arrives as a wheel event with ctrlKey set, and mouse users
// get Ctrl (or Cmd) + wheel - the same convention as web maps.
window.addEventListener("wheel", e => {
  if (!e.ctrlKey && !e.metaKey) e.stopPropagation();
}, { capture: true, passive: true });