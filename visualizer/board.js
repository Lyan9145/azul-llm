(() => {
  "use strict";

  const get = id => document.getElementById(id);
  const data = window.AZUL_REPLAYS;
  const game = data?.games?.match;
  if (!game?.frames?.length) {
    get("move-title").textContent = "未能读取棋谱";
    get("move-detail").textContent = "请将 replays.js 与棋盘页面放在同一个目录。";
    return;
  }

  const names = {blue: "蓝", yellow: "黄", red: "红", black: "黑", white: "白"};
  const colors = data.wall[0];
  const frames = game.frames;
  const roundStarts = new Map();
  let index = 0;
  let timer = null;

  function element(tag, classes, text) {
    const node = document.createElement(tag);
    if (classes) node.className = classes;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function tile(color, ghost = false) {
    const marker = color === "starting_player";
    const node = element("span", "tile " + color + (ghost ? " ghost" : ""), marker ? "1" : undefined);
    node.dataset.color = color;
    const label = marker ? "先手标记" : (ghost ? "待铺的" : "") + names[color] + "砖";
    node.title = label;
    node.setAttribute("role", "img");
    node.setAttribute("aria-label", label);
    return node;
  }

  function sum(counts) {
    return Object.values(counts).reduce((total, count) => total + count, 0);
  }

  function drawSupply(board, highlight) {
    const factories = board.factories.map((counts, number) => {
      const factory = element("div", "factory");
      const plate = element("div", "plate");
      const label = element("span", "factory-label", "F" + number);
      factory.setAttribute("aria-label", "工厂 " + number);
      if (highlight?.source === number) factory.classList.add("last-source");
      const group = element("div", "on-plate");
      for (const color of colors) {
        for (let n = 0; n < counts[color]; n++) group.append(tile(color));
      }
      if (group.childElementCount) plate.append(group);
      else plate.append(element("span", "empty-plate", "空盘"));
      factory.append(plate, label);
      return factory;
    });
    get("factories").replaceChildren(...factories);
    get("factory-total").textContent = board.factories.reduce((n, counts) => n + sum(counts), 0) + " 块";

    const tray = get("center-tray");
    const groups = [];
    if (board.first_player_marker === "center") {
      const item = element("div", "center-marker");
      item.append(tile("starting_player"), element("span", "", "先手标记"));
      groups.push(item);
    }
    for (const color of colors) {
      const count = board.center[color];
      if (!count) continue;
      const stack = element("div", "center-stack");
      stack.append(tile(color), element("span", "stack-count", "×" + count));
      groups.push(stack);
    }
    if (!groups.length) groups.push(element("span", "empty-tray", "暂无彩砖"));
    tray.replaceChildren(...groups);
    tray.classList.toggle("last-source", highlight?.source === -1);
    get("center-total").textContent = sum(board.center) + " 块";
  }

  function drawPlayer(board, seat, frame, highlight) {
    const active = frame.toPlay === seat;
    const winner = frame.result?.winners.includes(seat);
    const card = element("article", "player seat-" + seat + (active ? " active" : ""));
    card.setAttribute("aria-label", "玩家 " + seat + " 棋盘");
    const header = element("header", "player-header");
    const owner = element("div", "owner");
    owner.append(element("span", "seat-mark", "P" + seat), element("h2", "", "玩家 " + seat));
    if (active) owner.append(element("span", "role-tag", "行动中"));
    if (winner) owner.append(element("span", "role-tag winner", frame.result.winners.length > 1 ? "平局" : "胜者"));
    const score = element("div", "score");
    score.append(element("strong", "", board.score), element("span", "", "分"));
    header.append(owner, score);

    const fields = element("div", "board-fields");
    const patterns = element("section", "pattern-section");
    patterns.append(element("h3", "", "图案线"));
    for (const [row, line] of board.pattern_lines.entries()) {
      const slots = element("div", "pattern-row");
      if (highlight?.seat === seat && highlight.target === row) slots.classList.add("last-line");
      slots.append(element("span", "row-number", row + 1));
      for (let position = 0; position <= row; position++) {
        const cell = element("span", "slot");
        if (position >= row + 1 - line.count) cell.append(tile(line.color));
        slots.append(cell);
      }
      slots.title = "第 " + (row + 1) + " 条图案线，已放 " + line.count + " / " + (row + 1);
      patterns.append(slots);
    }
    const wall = element("section", "wall-section");
    wall.append(element("h3", "", "彩墙"));
    const grid = element("div", "wall");
    for (const [row, entries] of board.wall.entries()) {
      entries.forEach((color, col) => {
        const cell = element("span", "wall-cell" + (color ? " filled" : ""));
        cell.append(tile(color || data.wall[row][col], !color));
        grid.append(cell);
      });
    }
    wall.append(grid);
    fields.append(patterns, wall);

    const floor = element("div", "floor");
    if (highlight?.seat === seat && highlight.target === -1) floor.classList.add("last-line");
    floor.append(element("h3", "", "地板线"));
    const row = element("div", "floor-row");
    data.penalties.forEach((penalty, slot) => {
      const cell = element("span", "floor-cell");
      if (slot < board.floor.length) cell.append(tile(board.floor[slot]));
      cell.append(element("small", "", "−" + penalty));
      row.append(cell);
    });
    floor.append(row);
    if (!frame.result && frame.board.first_player_marker === seat) floor.append(element("span", "next-starter", "下轮先手"));
    card.append(header, fields, floor);
    return card;
  }

  function describeMove(frame, previous) {
    const icon = get("move-icon");
    icon.replaceChildren();
    let title;
    let detail;
    if (frame.move) {
      const m = frame.move;
      icon.append(tile(m.color));
      const source = m.source === -1 ? "中央区" : "F" + m.source;
      const target = m.target === -1 ? "地板线" : "第 " + (m.target + 1) + " 条图案线";
      title = "玩家 " + m.seat + " 从 " + source + " 取 " + m.count + " 块" + names[m.color] + "砖";
      detail = "动作 " + m.id + " · 放入" + target;
      if (previous.board.round_number !== frame.board.round_number) detail += " · 本轮已结算";
    } else {
      icon.append(element("i", "opening-mark"));
      title = "开局发牌";
      detail = "玩家 0 先手 · " + frame.legalCount + " 个合法动作";
    }
    if (frame.result) {
      detail = title + " · " + detail;
      title = (frame.result.winners.length === 2 ? "双方平局" : "玩家 " + frame.result.winners[0] + " 获胜")
        + " · " + frame.result.scores.join(" 比 ");
    }
    get("move-title").textContent = title;
    get("move-detail").textContent = detail;
  }

  function updatePlayButton() {
    const button = get("play");
    const label = timer !== null ? "暂停" : (index === frames.length - 1 ? "从头播放" : "播放");
    button.setAttribute("aria-label", label);
    button.title = label + "（空格键）";
    button.classList.toggle("playing", timer !== null);
    button.disabled = frames.length < 2;
  }

  function render() {
    const frame = frames[index];
    const previous = frames[index - 1];
    const highlight = !frame.result && previous?.board.round_number === frame.board.round_number ? frame.move : null;
    drawSupply(frame.board, highlight);
    get("players").replaceChildren(...frame.board.boards.map((board, seat) => drawPlayer(board, seat, frame, highlight)));
    describeMove(frame, previous);
    get("round").value = frame.board.round_number;
    get("previous").disabled = index === 0;
    get("next").disabled = index === frames.length - 1;
    const slider = get("scrub");
    slider.value = index;
    slider.style.setProperty("--progress", (100 * index / Math.max(1, frames.length - 1)) + "%");
    const position = index + " / " + (frames.length - 1) + " 手";
    get("position").textContent = position;
    slider.setAttribute("aria-valuetext", position);
    updatePlayButton();
  }

  function stop() {
    window.clearInterval(timer);
    timer = null;
  }

  function sourceRects(move) {
    const source = move.source === -1 ? get("center-tray") : get("factories").children[move.source];
    const rects = new Map();
    for (const piece of source.querySelectorAll(".tile")) {
      const color = piece.dataset.color;
      if (!rects.has(color)) rects.set(color, []);
      rects.get(color).push(piece.getBoundingClientRect());
    }
    return rects;
  }

  function animateDraft(origins, before, after) {
    const move = after.move;
    const card = get("players").children[move.seat];
    const oldBoard = before.board.boards[move.seat];
    const newBoard = after.board.boards[move.seat];
    const targets = [];
    if (move.target >= 0) {
      const added = newBoard.pattern_lines[move.target].count - oldBoard.pattern_lines[move.target].count;
      const row = card.querySelectorAll(".pattern-row")[move.target];
      targets.push(...Array.from(row.querySelectorAll(".tile")).slice(0, added));
    }
    targets.push(...Array.from(card.querySelectorAll(".floor-cell .tile")).slice(oldBoard.floor.length));
    if (move.source >= 0) {
      for (const stack of get("center-tray").querySelectorAll(".center-stack .tile")) {
        if (stack.dataset.color !== move.color && origins.has(stack.dataset.color)) targets.push(stack);
      }
    }
    for (const piece of targets) {
      const rects = origins.get(piece.dataset.color);
      if (!rects?.length) continue;
      // One tile represents a whole color stack in the center tray.
      const from = rects.length > 1 ? rects.shift() : rects[0];
      const to = piece.getBoundingClientRect();
      const dx = from.left + from.width / 2 - to.left - to.width / 2;
      const dy = from.top + from.height / 2 - to.top - to.height / 2;
      piece.style.zIndex = "3";
      const animation = piece.animate([
        {transform: "translate(" + dx + "px," + dy + "px) scale(" + from.width / to.width + ") rotate(-6deg)"},
        {transform: "none"}
      ], {duration: 420, easing: "cubic-bezier(.24,.64,.25,1)"});
      animation.onfinish = () => piece.style.removeProperty("z-index");
    }
  }

  function seek(position, animate = false) {
    const next = Math.max(0, Math.min(frames.length - 1, position));
    const before = frames[index];
    const after = frames[next];
    const showDraft = animate && next === index + 1 && !after.result &&
      before.board.round_number === after.board.round_number &&
      typeof Element.prototype.animate === "function" && !matchMedia("(prefers-reduced-motion: reduce)").matches;
    const origins = showDraft ? sourceRects(after.move) : null;
    index = next;
    render();
    if (origins) animateDraft(origins, before, after);
  }

  function goTo(position, animate = false) {
    stop();
    seek(position, animate);
  }

  function start() {
    if (frames.length < 2) return;
    if (index === frames.length - 1) index = 0;
    timer = window.setInterval(() => {
      const next = index + 1;
      if (next === frames.length - 1) stop();
      seek(next, true);
    }, 1400 / Number(get("speed").value));
    render();
  }

  function togglePlay() {
    if (timer === null) start();
    else { stop(); updatePlayButton(); }
  }

  get("replay-kind").textContent = data.matchLabel;
  get("seed").textContent = game.seed;
  for (const [step, frame] of frames.entries()) {
    const round = frame.board.round_number;
    if (!roundStarts.has(round)) roundStarts.set(round, step);
  }
  const options = Array.from(roundStarts.keys(), round => new Option("第 " + round + " 轮", round));
  get("round").replaceChildren(...options);
  get("scrub").max = frames.length - 1;

  get("previous").addEventListener("click", () => goTo(index - 1));
  get("next").addEventListener("click", () => goTo(index + 1, true));
  get("play").addEventListener("click", togglePlay);
  get("scrub").addEventListener("input", event => goTo(Number(event.target.value)));
  get("round").addEventListener("change", event => goTo(roundStarts.get(Number(event.target.value))));
  get("speed").addEventListener("change", () => {
    if (timer !== null) { stop(); start(); }
  });
  document.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.target.matches("input, select, textarea")) return;
    if (event.key === "ArrowLeft") goTo(index - 1);
    else if (event.key === "ArrowRight") goTo(index + 1, true);
    else if (event.code === "Space" && !event.target.closest("button")) togglePlay();
    else return;
    event.preventDefault();
  });
  render();
})();
