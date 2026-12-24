/* Interactive Steering Visualizer.
 *
 * Drawn to match the manuscript figures rather than the web defaults it used
 * to carry: the same Brewer palette as plot_style.py, the same Noto Sans the
 * figure labels are set in, hairline axes, and no panel fill. The canvas is
 * backed at device resolution, so the labels are type rather than a blurred
 * bitmap on a retina screen.
 */
document.addEventListener('DOMContentLoaded', () => {
  const angleSlider = document.getElementById('angle-slider');
  const alphaSlider = document.getElementById('alpha-slider');
  const angleVal = document.getElementById('angle-val');
  const alphaVal = document.getElementById('alpha-val');

  const cosVal = document.getElementById('cos-val');
  const penaltyVal = document.getElementById('penalty-val');
  const magVal = document.getElementById('mag-val');
  const stateVal = document.getElementById('state-val');

  const canvas = document.getElementById('vector-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  /* plot_style.py, verbatim. */
  const TEAL = '#1B9E77';
  const ORANGE = '#D95F02';
  const PURPLE = '#7570B3';
  const GRAY = '#8C8C8C';
  const INK = '#333333';
  const GRID = '#E6E6E6';

  const FONT = '"Noto Sans", system-ui, -apple-system, sans-serif';
  const ASPECT = 0.80;          // height / width
  const MAX_UNIT = 185;         // px per unit vector; the zoom ceiling
  const LABEL_PAD = 34;         // px kept clear at the right for arrow labels

  let W = 420, H = 311;

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    W = Math.max(280, rect.width || 420);
    H = Math.round(W * ASPECT);
    canvas.style.height = H + 'px';
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  /* ---- arrows ------------------------------------------------------- */

  function arrow(fromX, fromY, toX, toY, colour, dashed) {
    const head = 8.5;
    const theta = Math.atan2(toY - fromY, toX - fromX);
    const len = Math.hypot(toX - fromX, toY - fromY);
    if (len < 1) return;

    // Stop the shaft short of the tip so the stroke never shows through the
    // head and leaves a notch at its point.
    const shaft = Math.max(0, len - head * 0.85);
    const sx = fromX + shaft * Math.cos(theta);
    const sy = fromY + shaft * Math.sin(theta);

    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    ctx.lineWidth = 1.9;
    ctx.lineCap = 'round';
    ctx.setLineDash(dashed ? [5, 4] : []);
    ctx.beginPath();
    ctx.moveTo(fromX, fromY);
    ctx.lineTo(sx, sy);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.moveTo(toX, toY);
    ctx.lineTo(toX - head * Math.cos(theta - 0.38), toY - head * Math.sin(theta - 0.38));
    ctx.lineTo(toX - head * 0.68 * Math.cos(theta), toY - head * 0.68 * Math.sin(theta));
    ctx.lineTo(toX - head * Math.cos(theta + 0.38), toY - head * Math.sin(theta + 0.38));
    ctx.closePath();
    ctx.fill();
  }

  // Every label is knocked out of whatever sits behind it. At the extremes of
  // the sliders the vectors crowd together and labels inevitably cross a line
  // or another label; a halo keeps all of them readable without having to
  // solve placement for every combination of theta and alpha.
  function label(text, x, y, colour, align, baseline, size) {
    ctx.font = `500 ${size || 12.5}px ${FONT}`;
    ctx.textAlign = align || 'left';
    ctx.textBaseline = baseline || 'alphabetic';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = '#ffffff';
    ctx.strokeText(text, x, y);
    ctx.fillStyle = colour;
    ctx.fillText(text, x, y);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
  }

  /* ---- the frame ---------------------------------------------------- */

  function draw(angleDeg, alpha) {
    const rad = (angleDeg * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const dhMag = alpha * (1 - cos);

    ctx.clearRect(0, 0, W, H);

    const originX = W * 0.30;
    const originY = H * 0.80;

    // Both axes run the full canvas, so the negative half of each stays
    // visible and the quadrant you are in is never in doubt. The origin sits
    // low and left because theta in [0, 180] keeps every vector in the upper
    // half-plane, and Delta h only ever points along +v. Only a stub of each
    // negative axis is needed to read as an axis, so the rest of the canvas
    // goes to the part of the plane the vectors actually occupy.
    const upRoom = originY - 20;
    const rightRoom = W - originX - LABEL_PAD;
    const leftRoom = originX - 16;

    // Fit to whichever edge binds, then clamp. At the default settings
    // nothing is near an edge, so the ceiling is what decides the zoom.
    const unitsUp = Math.max(sin, 0.3);
    const unitsRight = Math.max(1.12, cos + dhMag);
    const unitsLeft = Math.max(-cos, 0.02);   // h swings left past theta = 90
    const unit = Math.min(MAX_UNIT,
                          upRoom / unitsUp,
                          rightRoom / unitsRight,
                          leftRoom / unitsLeft);

    /* axes */
    ctx.strokeStyle = GRID;
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(10, originY);
    ctx.lineTo(W - 10, originY);
    ctx.moveTo(originX, 8);
    ctx.lineTo(originX, H - 8);
    ctx.stroke();

    /* Upper half of the unit circle: shows that h is a unit vector and fixes
       the scale. Only the half theta can reach, so it never runs off the
       bottom of the canvas. */
    ctx.beginPath();
    ctx.arc(originX, originY, unit, Math.PI, 0);
    ctx.stroke();

    const hx = originX + unit * cos;
    const hy = originY - unit * sin;
    const dhLen = dhMag * unit;
    const px = hx + dhLen;
    const py = hy;

    /* theta arc, swept from +v round to h */
    if (angleDeg > 2.5) {
      const r = Math.min(34, unit * 0.32);
      ctx.strokeStyle = GRAY;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(originX, originY, r, 0, -rad, true);
      ctx.stroke();
      const text = `θ = ${Math.round(angleDeg)}°`;
      if (angleDeg < 22) {
        // The wedge is too narrow to hold the label: h and the axis are only
        // a few degrees apart. Drop it below the axis, which is clear here.
        label(text, originX + r + 16, originY + 15, GRAY, 'left', 'middle', 11.5);
      } else {
        // A wide arc puts the bisector near vertical, where the label would
        // land on top of a nearly horizontal Delta h. Push it clear.
        const mid = rad / 2;
        const lr = r + 13 + (angleDeg > 140 ? 14 : 0);
        label(text,
              originX + lr * Math.cos(mid),
              originY - lr * Math.sin(mid),
              GRAY, 'left', 'middle', 11.5);
      }
    }

    /* v: the reasoning vector, unit length along +x */
    arrow(originX, originY, originX + unit, originY, PURPLE);
    label('v', originX + unit, originY + 17, PURPLE, 'center', 'top', 13);

    /* h: the hidden state. The label sits on the perpendicular pointing away
       from the +v side, so it never lands under Delta h. */
    arrow(originX, originY, hx, hy, INK);
    label('h', hx - 18 * sin, hy - 18 * cos - 3, INK, 'center', 'middle', 13);

    /* Δh: the correction, always parallel to v */
    if (dhLen > 1.5) {
      arrow(hx, hy, px, py, TEAL);
      if (dhLen < 46) {
        // Too short to carry a label over its middle without running into h.
        label('Δh', px, py - 13, TEAL, 'center', 'bottom', 12.5);
      } else {
        label('Δh', hx + dhLen * 0.42, hy - 10, TEAL, 'center', 'bottom', 12.5);
      }
    }

    /* h′ = h + Δh */
    if (dhLen > 1.5) {
      arrow(originX, originY, px, py, ORANGE, true);
      label('h′', px + 9, py + 1, ORANGE, 'left', 'middle', 13);
    } else {
      label('h′ = h', hx + 11, hy - 1, ORANGE, 'left', 'middle', 12);
    }
  }

  /* ---- readouts ----------------------------------------------------- */

  function updateReadouts(angleDeg, alpha) {
    const cos = Math.cos((angleDeg * Math.PI) / 180);
    const penalty = 1 - cos;

    angleVal.textContent = `${angleDeg}°`;
    alphaVal.textContent = alpha.toFixed(2);
    cosVal.textContent = cos.toFixed(3);
    penaltyVal.textContent = penalty.toFixed(3);
    magVal.textContent = (alpha * penalty).toFixed(3);

    if (angleDeg < 45) {
      stateVal.textContent = 'Collinear';
      stateVal.style.color = GRAY;
    } else if (angleDeg > 120) {
      stateVal.textContent = 'Divergent';
      stateVal.style.color = ORANGE;
    } else {
      stateVal.textContent = 'Nominal';
      stateVal.style.color = TEAL;
    }
  }

  /* ---- animation ---------------------------------------------------- */

  const reduceMotion = window.matchMedia
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let shownAngle = parseFloat(angleSlider.value);
  let shownAlpha = parseFloat(alphaSlider.value);
  let frame = null;

  function settle() {
    const targetAngle = parseFloat(angleSlider.value);
    const targetAlpha = parseFloat(alphaSlider.value);

    // Exponential ease toward the slider. Dragging retargets mid-flight
    // instead of restarting, so the arrows track the thumb without stepping.
    const k = 0.22;
    shownAngle += (targetAngle - shownAngle) * k;
    shownAlpha += (targetAlpha - shownAlpha) * k;

    const done = Math.abs(targetAngle - shownAngle) < 0.05
              && Math.abs(targetAlpha - shownAlpha) < 0.0015;
    if (done) {
      shownAngle = targetAngle;
      shownAlpha = targetAlpha;
    }

    draw(shownAngle, shownAlpha);
    frame = done ? null : requestAnimationFrame(settle);
  }

  function onInput() {
    updateReadouts(parseFloat(angleSlider.value), parseFloat(alphaSlider.value));
    if (reduceMotion) {
      shownAngle = parseFloat(angleSlider.value);
      shownAlpha = parseFloat(alphaSlider.value);
      draw(shownAngle, shownAlpha);
      return;
    }
    if (frame === null) frame = requestAnimationFrame(settle);
  }

  function redraw() {
    resize();
    draw(shownAngle, shownAlpha);
  }

  angleSlider.addEventListener('input', onInput);
  alphaSlider.addEventListener('input', onInput);
  window.addEventListener('resize', redraw);

  updateReadouts(shownAngle, shownAlpha);
  redraw();

  // Canvas text is rasterized at draw time, so a first paint that beats the
  // webfont bakes the fallback face into the bitmap. Redraw once Noto Sans
  // has actually loaded, not merely when the stylesheet has.
  if (document.fonts) {
    document.fonts.load(`500 13px ${FONT}`).then(redraw).catch(() => {});
    document.fonts.ready.then(redraw);
  }
});
