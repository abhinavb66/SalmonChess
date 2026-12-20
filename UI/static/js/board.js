const CM = "https://unpkg.com/cm-chessboard@8.12.12/";

//cm-chessboard wrapper: position + last-move markers, legal-move input with promotion dialog
export async function createBoard(el, {pieces, theme}) {
  const {Chessboard, INPUT_EVENT_TYPE, COLOR, FEN} = await import(CM + "src/Chessboard.js");
  const {Markers, MARKER_TYPE} = await import(CM + "src/extensions/markers/Markers.js");
  const {Arrows, ARROW_TYPE} = await import(CM + "src/extensions/arrows/Arrows.js");
  const {PromotionDialog, PROMOTION_DIALOG_RESULT_TYPE} = await import(CM + "src/extensions/promotion-dialog/PromotionDialog.js");

  const cb = new Chessboard(el, {
    position: FEN.start,
    assetsUrl: CM + "assets/",
    style: {cssClass: theme, borderType: "thin", pieces: {file: `pieces/${pieces}.svg`}},
    extensions: [{class: Markers}, {class: Arrows}, {class: PromotionDialog}],
  });

  let fen = "";
  let legal = [];
  const clearInputMarks = () => { cb.removeMarkers(MARKER_TYPE.frame); cb.removeMarkers(MARKER_TYPE.dot); };

  return {
    async show(newFen, lastMoveUci, {arrow = false} = {}) {
      fen = newFen;
      cb.removeMarkers(MARKER_TYPE.square);
      cb.removeArrows();
      await cb.setPosition(newFen, true);
      if (lastMoveUci) {
        const from = lastMoveUci.slice(0, 2), to = lastMoveUci.slice(2, 4);
        cb.addMarker(MARKER_TYPE.square, from);
        cb.addMarker(MARKER_TYPE.square, to);
        if (arrow) cb.addArrow(ARROW_TYPE.danger, from, to);
      }
    },
    setOrientation: (c) => cb.setOrientation(c),
    flip: () => cb.setOrientation(cb.getOrientation() === "w" ? "b" : "w"),
    orientation: () => cb.getOrientation(),
    enableInput(legalUcis, color, onMove) {
      legal = legalUcis;
      cb.enableMoveInput((e) => {
        switch (e.type) {
          case INPUT_EVENT_TYPE.moveInputStarted: {
            const targets = legal.filter((u) => u.startsWith(e.squareFrom));
            if (!targets.length) return false;
            cb.addMarker(MARKER_TYPE.frame, e.squareFrom);
            targets.forEach((u) => cb.addMarker(MARKER_TYPE.dot, u.slice(2, 4)));
            return true;
          }
          case INPUT_EVENT_TYPE.validateMoveInput: {
            const uci = e.squareFrom + e.squareTo;
            if (legal.includes(uci)) { onMove(uci); return true; }
            if (legal.includes(uci + "q")) {
              cb.showPromotionDialog(e.squareTo, color, (r) => {
                if (r.type === PROMOTION_DIALOG_RESULT_TYPE.pieceSelected) onMove(uci + r.piece[1].toLowerCase());
                else cb.setPosition(fen, true); //canceled: snap the pawn back
              });
              return true;
            }
            return false;
          }
          case INPUT_EVENT_TYPE.moveInputCanceled:
          case INPUT_EVENT_TYPE.moveInputFinished:
            clearInputMarks();
        }
      }, color === "w" ? COLOR.white : COLOR.black);
    },
    disableInput() { cb.disableMoveInput(); clearInputMarks(); },
    destroy() { cb.destroy(); },
  };
}
