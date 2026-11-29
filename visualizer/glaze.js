// Draw the ceramic faces once. The same artwork is used on plates, walls and floors.
(() => {
  "use strict";

  const palettes = {
    blue:  ["#4e89c9", "#20559f", "#ebeeda", "#83cadd"],
    yellow:["#f4c35e", "#d69a35", "#74522f", "#fff0b8"],
    red:   ["#dd7559", "#ad4539", "#fff0d4", "#f5b180"],
    black: ["#30535b", "#172f39", "#b4d5c6", "#6caba9"],
    white: ["#fffbeb", "#e1e1d5", "#416794", "#bb9e58"]
  };

  function canvas(size) {
    const node = document.createElement("canvas");
    node.width = node.height = size;
    return node;
  }

  function repeat(ctx, count, draw, offset = 0) {
    for (let n = 0; n < count; n++) {
      ctx.save();
      ctx.rotate(offset + n * Math.PI * 2 / count);
      draw();
      ctx.restore();
    }
  }

  function dot(ctx, x, y, radius, fill) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
  }

  function polygon(ctx, points, fill, stroke) {
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (const point of points.slice(1)) ctx.lineTo(...point);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.stroke(); }
  }

  function petal(ctx, ink, inner) {
    ctx.beginPath();
    ctx.moveTo(0, -4);
    ctx.bezierCurveTo(-14, -17, -15, -31, 0, -42);
    ctx.bezierCurveTo(15, -31, 14, -17, 0, -4);
    ctx.fillStyle = ink;
    ctx.fill();
    ctx.strokeStyle = inner;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(0, -11);
    ctx.quadraticCurveTo(-4, -23, 0, -32);
    ctx.stroke();
  }

  function tileFace(name, [light, dark, ink, detail]) {
    const face = canvas(112);
    const ctx = face.getContext("2d");
    const glaze = ctx.createLinearGradient(0, 0, 102, 112);
    glaze.addColorStop(0, light);
    glaze.addColorStop(1, dark);
    ctx.fillStyle = glaze;
    ctx.fillRect(0, 0, 112, 112);
    ctx.strokeStyle = ink;
    ctx.globalAlpha = 0.62;
    ctx.lineWidth = 1.8;
    ctx.strokeRect(5, 5, 102, 102);
    ctx.globalAlpha = 1;
    ctx.translate(56, 56);
    ctx.lineJoin = "round";
    if (name === "blue") {
      repeat(ctx, 4, () => petal(ctx, ink, dark));
      repeat(ctx, 4, () => dot(ctx, 0, -33, 3.5, detail), Math.PI / 4);
    } else if (name === "yellow") {
      repeat(ctx, 8, () => polygon(ctx, [[0,-42],[5,-17],[0,-10],[-5,-17]], detail, ink));
      dot(ctx, 0, 0, 14, ink);
      dot(ctx, 0, 0, 9, detail);
    } else if (name === "red") {
      repeat(ctx, 4, () => {
        polygon(ctx, [[0,-43],[13,-23],[0,-11],[-13,-23]], ink);
        polygon(ctx, [[0,-32],[5,-24],[0,-18],[-5,-24]], dark);
      }, Math.PI / 4);
      repeat(ctx, 4, () => dot(ctx, 0, -35, 4, detail));
    } else if (name === "black") {
      ctx.lineWidth = 3.4;
      polygon(ctx, [[0,-42],[42,0],[0,42],[-42,0]], null, detail);
      polygon(ctx, [[-28,-28],[28,-28],[28,28],[-28,28]], null, ink);
      repeat(ctx, 4, () => polygon(ctx, [[0,-25],[6,-9],[0,-3],[-6,-9]], ink));
    } else {
      repeat(ctx, 4, () => {
        ctx.lineWidth = 3;
        ctx.strokeStyle = ink;
        ctx.beginPath();
        ctx.moveTo(-17, -36);
        ctx.bezierCurveTo(-8, -39, -1, -32, 0, -18);
        ctx.bezierCurveTo(1, -32, 8, -39, 17, -36);
        ctx.stroke();
        petal(ctx, ink, light);
      }, Math.PI / 4);
      repeat(ctx, 4, () => dot(ctx, 0, -29, 3, detail));
    }
    dot(ctx, 0, 0, 6, name === "yellow" ? dark : detail);
    repeat(ctx, 4, () => {
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.arc(-46, -46, 9, 0, Math.PI / 2);
      ctx.stroke();
    });
    return face.toDataURL();
  }

  function porcelainPlate() {
    const face = canvas(248);
    const ctx = face.getContext("2d");
    ctx.translate(124, 124);
    const china = ctx.createRadialGradient(-17, -25, 6, 0, 0, 121);
    china.addColorStop(0, "#fffdf0");
    china.addColorStop(0.72, "#edebdb");
    china.addColorStop(0.82, "#fbfaf0");
    china.addColorStop(0.94, "#e5dec8");
    china.addColorStop(1, "#f8f2dc");
    dot(ctx, 0, 0, 120, china);
    function rim(radius, width, color) {
      ctx.beginPath();
      ctx.arc(0, 0, radius, 0, 2 * Math.PI);
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
    rim(117, 2.2, "#948350");
    rim(113, 2, "#486e87");
    rim(96, 2.2, "#4a7188");
    rim(92, 1.1, "#b9a26a");
    repeat(ctx, 40, () => {
      ctx.beginPath();
      ctx.moveTo(-5, -103);
      ctx.quadraticCurveTo(-6, -111, 1, -109);
      ctx.quadraticCurveTo(7, -105, 4, -99);
      ctx.quadraticCurveTo(2, -105, -5, -103);
      ctx.fillStyle = "#69889a";
      ctx.fill();
    });
    ctx.globalAlpha = 0.14;
    repeat(ctx, 8, () => petal(ctx, "#527c91", "#f7f4e5"));
    return face.toDataURL();
  }

  const style = document.documentElement.style;
  for (const [name, palette] of Object.entries(palettes)) {
    style.setProperty("--tile-" + name, 'url("' + tileFace(name, palette) + '")');
  }
  style.setProperty("--plate-art", 'url("' + porcelainPlate() + '")');
})();
