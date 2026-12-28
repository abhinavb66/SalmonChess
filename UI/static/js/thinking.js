//The Lab's "what the bot is thinking" card, from GET /api/thinking
import {esc} from "./play.js";

//12345 -> "12k", 1234567 -> "1.2M"
const short = (n) => n < 1000 ? String(n) : n < 1e6 ? (n / 1000).toFixed(n < 1e4 ? 1 : 0) + "k" : (n / 1e6).toFixed(1) + "M";
const LINE_PLIES = 8; //beyond this a line is mostly guesswork
const percent = (p) => (p < 1 ? "<1" : Math.round(p)) + "%";
const pawns = (cp) => Math.abs(cp) < 5 ? "0.0" : (cp > 0 ? "+" : "") + (cp / 100).toFixed(1);
const scoreText = (s) => !s ? "" : "mate" in s ? (s.mate > 0 ? "mate in " : "mated in ") + Math.abs(s.mate) : pawns(s.cp);

//scores are from the bot's own side
function verdict(score) {
  if (!score) return "";
  if ("mate" in score) {
    return score.mate > 0 ? `It sees a forced mate in ${score.mate}.` : `It sees that it gets mated in ${-score.mate}.`;
  }
  const cp = score.cp;
  if (Math.abs(cp) < 30) return "It rates the position about even.";
  return `It reckons it is ${cp > 0 ? "ahead" : "behind"} by ${(Math.abs(cp) / 100).toFixed(1)} pawns.`;
}

//"12. Nf3 e5 13. Nxe5", or "12... e5 13. Nf3" when Black is to move
function line(t) {
  return t.pv.slice(0, LINE_PLIES).map((san, i) => {
    const k = i + (t.color === "b" ? 1 : 0), n = t.move_number + Math.floor(k / 2);
    return (k % 2 === 0 ? n + ". " : i === 0 ? n + "... " : "") + san;
  }).join(" ");
}

function headline(t, name) {
  const top = t.candidates[0], b = (s) => `<strong>${esc(s)}</strong>`, who = esc(name);
  if (!t.active) {
    if (t.only_move) return `${who} played ${b(t.move)}, its only legal move.`;
    if (t.kind === "policy") return `${who} played ${b(t.move)} on instinct: no search, just its first impression.`;
    if (!t.kind) return `${who} played ${b(t.move)} without searching.`;
    const share = t.kind === "tree" && top && top.san === t.move ? `, after giving it ${percent(top.share)} of its attention` : "";
    return `${who} chose ${b(t.move)}${share}.`;
  }
  if (!top) return `${who} is thinking…`;
  return `${who} is considering ${b(top.san)}${t.kind === "tree" ? ", " + percent(top.share) : ""}`;
}

function rows(t) {
  if (!t.candidates.length || t.only_move) return "";
  const body = t.kind === "depth"
    ? t.candidates.slice(0, 4).map((c, i) => `<tr${i ? "" : ' class="top"'}><td>${esc(c.san)}</td><td class="why">${i ? "earlier favourite, " : "favourite "}at depth ${c.depth}</td><td>${esc(scoreText(c.score))}</td></tr>`)
    : t.candidates.map((c, i) => `<tr${i ? "" : ' class="top"'}><td>${esc(c.san)}</td><td class="bar"><i style="width:${Math.min(100, c.share)}%"></i></td><td>${percent(c.share)}</td></tr>`);
  const caption = t.kind === "depth" ? "Best move so far, and what it preferred before"
    : t.kind === "tree" ? "Where its attention is going" : "How much each move appeals to it";
  return `<div class="note">${caption}</div><table class="cands">${body.join("")}</table>`;
}

function stats(t) {
  if (t.kind === "tree") return [`${short(t.nodes)} positions tried`, t.nps ? `${short(t.nps)} a second` : ""];
  if (t.kind === "depth") return [`Looking ${t.depth} half-moves ahead`, `${short(t.nodes)} positions`, t.nps ? `${short(t.nps)} a second` : ""];
  return [];
}

//waiting: an engine is to move and nothing is known about this search yet
export function thinkingHtml(t, name, waiting) {
  if (waiting) {
    return `<div class="say">${esc(name)} is thinking…</div>`;
  }
  if (!t) return `<div class="note">What ${esc(name)} is considering shows here when it moves.</div>`;
  const facts = stats(t).filter(Boolean).join(" · ");
  const best = t.pv.length > 1 && !t.only_move ? `<div class="pvline"><span class="note">Expected line</span> ${esc(line(t))}</div>` : "";
  const said = t.kind === "policy" || t.only_move ? "" : verdict(t.score);
  return `<div class="say">${headline(t, name)}</div>${said ? `<div class="verdict">${said}</div>` : ""}${rows(t)}${best}${facts ? `<div class="note">${facts}</div>` : ""}`;
}
