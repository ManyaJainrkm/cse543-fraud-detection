// Builds presentation/Group_4_Final_Presentation.pptx (the 4-minute talk before the live demo).
// Run: node presentation/build_deck.js   (Node 18+, with pptxgenjs, react, react-dom, react-icons, sharp)
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
// Optional: APPLY_THEME=<path to apply_theme.js> writes THEME's colors into the deck's theme part.
const applyTheme = process.env.APPLY_THEME ? require(process.env.APPLY_THEME).applyTheme : null;

const OUT = path.join(__dirname, "Group_4_Final_Presentation.pptx");
const THEME = {
  name: "Fraud Signal",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "FFFFFF", dk2: "14213D", lt2: "F4F6F9",
    accent1: "E63946", accent2: "2A9D8F", accent3: "F4A261", accent4: "8D99AE",
    accent5: "457B9D", accent6: "1D3557", hlink: "457B9D", folHlink: "8D99AE",
  },
};
const HEX = THEME.colors;

async function icon(Component, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Component, { color: "#" + color, size }));
  const png = await sharp(Buffer.from(svg)).resize(size, size).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.title = "Detecting Payment Fraud with LightGBM and BiLSTM";
  pres.author = "CSE 543 Group 4";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "DARK",
    background: { color: HEX.dk2 },
    objects: [],
    slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, color: "8D99AE", fontSize: 10, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: HEX.lt1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 9.9, h: 0.85, fontSize: 30, align: "left",
        bold: true, color: C.text1, fontFace: THEME.headFontFace, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "CSE 543 Information Assurance · Group 4", options: { x: 0.6, y: 6.95, w: 6, h: 0.3,
        fontSize: 10, color: "8D99AE", margin: 0 } } },
    ],
    slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, color: "8D99AE", fontSize: 10, align: "right" },
  });

  // Speaker chip, top right of every slide: who talks on this slide.
  function speaker(slide, name, dark = false) {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 10.7, y: 0.5, w: 2.05, h: 0.5, rectRadius: 0.25,
      fill: { color: dark ? "1D3557" : HEX.lt2 }, line: { type: "none" }, objectName: "Speaker chip" });
    slide.addText([{ text: "Speaker: ", options: {} }, { text: name, options: { bold: true } }],
      { x: 10.7, y: 0.5, w: 2.05, h: 0.5, align: "center", valign: "middle", fontSize: 14, margin: 0,
        color: dark ? "FFFFFF" : HEX.dk2, isTextBox: true, objectName: "Speaker name" });
  }

  function iconCircle(slide, data, x, y, d, fill) {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" } });
    const pad = d * 0.24;
    slide.addImage({ data, x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad });
  }

  const ic = {
    shield: await icon(fa.FaShieldAlt, "FFFFFF"),
    money: await icon(fa.FaMoneyBillWave, "FFFFFF"),
    user: await icon(fa.FaUserSlash, "FFFFFF"),
    bolt: await icon(fa.FaBolt, "FFFFFF"),
    times: await icon(fa.FaTimes, "FFFFFF"),
    check: await icon(fa.FaCheck, "FFFFFF"),
    play: await icon(fa.FaPlay, "FFFFFF"),
  };

  // ------------------------------------------------------------ 1 title
  pres.addSection({ title: "Presentation" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Presentation" });
  iconCircle(s, ic.shield, 0.8, 0.85, 0.9, HEX.accent1);
  s.addText("Detecting Payment Fraud with LightGBM and BiLSTM", { x: 0.8, y: 2.0, w: 11.5, h: 1.5,
    fontSize: 44, bold: true, color: "FFFFFF", fontFace: THEME.headFontFace, margin: 0, valign: "top", isTextBox: true });
  s.addText("Credit card and digital-wallet fraud detection with explainable AI", { x: 0.8, y: 3.55, w: 11.5,
    h: 0.5, fontSize: 22, color: "CADCFC", margin: 0, isTextBox: true });
  s.addText("CSE 543 Information Assurance · Group 4 · Fall 2026 · Instructor: Prof. Stephen S. Yau",
    { x: 0.8, y: 4.35, w: 11.5, h: 0.4, fontSize: 16, color: "8D99AE", margin: 0, isTextBox: true });
  const team = ["Vaibhav Abhiramacheri", "Siddarthan Aravindan", "Manya Jain (Leader)", "Ishansh Sharma",
    "Tejas Sundararaman", "Rajguru Thevar (Deputy Leader)", "Swati Sujeet Ulligeri", "Kanishq Upadhyay"];
  team.forEach((name, i) => {
    s.addText(name, { x: 0.8 + (i % 4) * 2.95, y: 5.35 + Math.floor(i / 4) * 0.5, w: 2.9, h: 0.45, fontSize: 14,
      color: "FFFFFF", margin: 0, isTextBox: true });
  });
  speaker(s, "Manya", true);
  s.addNotes("MANYA (about 15 s): Good morning. We are Group 4, and our project detects fraudulent credit card " +
    "and digital-wallet transactions with two AI models, LightGBM and a bidirectional LSTM, and explains their " +
    "decisions with SHAP. I'll give the context, Rajguru will show how we built it, and then each of us will " +
    "demo the part we built live.");

  // ------------------------------------------------------------ 2 problem
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Presentation" });
  s.addText("Fraud is rare, and every mistake costs", { placeholder: "title" });
  speaker(s, "Manya");
  const stats = [["0.17%", "of 284,807 card transactions are fraud"], ["1 in 579", "transactions is fraudulent"],
    ["ms", "to approve or block each payment"]];
  stats.forEach(([big, small], i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 3.8, h: 2.1, rectRadius: 0.12,
      fill: { color: HEX.lt2 }, line: { type: "none" } });
    s.addText(big, { x: x + 0.3, y: 1.75, w: 3.2, h: 1.1, fontSize: 54, bold: true, color: i === 0 ? C.accent1 : C.text1,
      fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
    s.addText(small, { x: x + 0.3, y: 2.85, w: 3.2, h: 0.65, fontSize: 16, color: "5C677D", margin: 0,
      valign: "top", isTextBox: true });
  });
  const costs = [[ic.money, HEX.accent1, "Missed fraud", "Direct financial loss for the customer and the bank"],
    [ic.user, HEX.accent3, "False alarm", "A legitimate customer is blocked and an analyst must review it"]];
  costs.forEach(([data, color, head, body], i) => {
    const x = 0.6 + i * 6.15;
    iconCircle(s, data, x, 4.3, 0.95, color);
    s.addText(head, { x: x + 1.2, y: 4.25, w: 4.6, h: 0.5, fontSize: 22, bold: true, color: C.text1, margin: 0,
      isTextBox: true });
    s.addText(body, { x: x + 1.2, y: 4.75, w: 4.6, h: 0.8, fontSize: 16, color: "5C677D", margin: 0, valign: "top",
      isTextBox: true });
  });
  s.addText("Accuracy is meaningless here: predicting \"never fraud\" is 99.83% accurate.",
    { x: 0.6, y: 5.95, w: 12, h: 0.5, fontSize: 18, italic: true, color: C.accent1, margin: 0, isTextBox: true });
  s.addNotes("MANYA (about 40 s): Card and wallet payments are authorized in milliseconds, and each decision can " +
    "go wrong two ways. A missed fraud is money lost; a false alarm blocks a real customer and costs analyst " +
    "time. Fraud is also extremely rare: in the ULB credit card dataset only 492 of 284,807 transactions, about " +
    "one in 579, are fraud. So a model that never flags anything is 99.8% accurate and useless. That is why we " +
    "measure with PR-AUC, precision, recall and alerts per 10,000 transactions instead of accuracy.");

  // ------------------------------------------------------------ 3 starting point
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Presentation" });
  s.addText("We rebuilt a broken public implementation", { placeholder: "title" });
  speaker(s, "Rajguru");
  const gaps = [["Preprocessing broke on the raw columns", "Validated preprocessing, scaler fitted on train only"],
    ["Test set used for validation (leakage)", "Separate validation set; test set used once"],
    ["Trained models never saved", "Every model saved and shared"],
    ["BiLSTM fed length-one \"sequences\"", "Real time-ordered windows of 21 transactions"],
    ["No class-imbalance handling", "SMOTE, undersampling and class weighting compared"],
    ["No explainability", "SHAP for both LightGBM and the BiLSTM"]];
  s.addText("Reference repository", { x: 1.35, y: 1.45, w: 5, h: 0.4, fontSize: 16, bold: true, color: "8D99AE",
    margin: 0, isTextBox: true });
  s.addText("Our pipeline", { x: 7.35, y: 1.45, w: 5, h: 0.4, fontSize: 16, bold: true, color: C.accent2, margin: 0,
    isTextBox: true });
  gaps.forEach(([bad, good], i) => {
    const y = 1.95 + i * 0.78;
    iconCircle(s, ic.times, 0.7, y + 0.06, 0.48, HEX.accent1);
    s.addText(bad, { x: 1.35, y, w: 5.2, h: 0.6, fontSize: 16, color: C.text1, valign: "middle", margin: 0,
      isTextBox: true });
    iconCircle(s, ic.check, 6.7, y + 0.06, 0.48, HEX.accent2);
    s.addText(good, { x: 7.35, y, w: 5.4, h: 0.6, fontSize: 16, color: C.text1, bold: true, valign: "middle",
      margin: 0, isTextBox: true });
  });
  s.addNotes("RAJGURU (about 40 s): We started from a public open-source repository that combined LightGBM and " +
    "a BiLSTM on this dataset, following the LightGBM approach of Iscan et al. When we reviewed it we found six " +
    "problems: it crashed on the raw data, it tuned on the test set, it never saved its models, its 'sequence' " +
    "model saw one transaction at a time, and it had no imbalance handling and no explanations. So we kept only " +
    "the model pairing and rebuilt everything else.");

  // ------------------------------------------------------------ 4 pipeline
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Presentation" });
  s.addText("Eight modules, eight owners, one contract", { placeholder: "title" });
  speaker(s, "Rajguru");
  const modules = [["1", "Data & split", "Vaibhav"], ["2", "Imbalance", "Siddarthan"], ["3", "LightGBM", "Tejas"],
    ["4", "Sequence windows", "Ishansh"], ["5", "BiLSTM", "Swati"], ["6", "Evaluation", "Manya"],
    ["7", "Explainability (SHAP)", "Rajguru"], ["8", "Checks & full run", "Kanishq"]];
  const cardW = 2.75, gap = 0.4, rowY = [1.7, 3.95];
  modules.forEach(([n, name, who], i) => {
    const row = Math.floor(i / 4), col = i % 4;
    const x = 0.6 + col * (cardW + gap), y = rowY[row];
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: cardW, h: 1.6, rectRadius: 0.12,
      fill: { color: HEX.lt2 }, line: { type: "none" } });
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fill: { color: HEX.accent1 },
      line: { type: "none" } });
    s.addText(n, { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: "FFFFFF",
      align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(name, { x: x + 0.25, y: y + 0.8, w: cardW - 0.4, h: 0.4, fontSize: 17, bold: true, color: C.text1,
      margin: 0, isTextBox: true });
    s.addText(who, { x: x + 0.25, y: y + 1.17, w: cardW - 0.4, h: 0.3, fontSize: 14, color: "5C677D", margin: 0,
      isTextBox: true });
    if (col < 3) {
      s.addShape(pres.shapes.CHEVRON, { x: x + cardW + 0.11, y: y + 0.62, w: 0.18, h: 0.36,
        fill: { color: "8D99AE" }, line: { type: "none" } });
    }
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.95, w: 12.1, h: 0.6, rectRadius: 0.1,
    fill: { color: HEX.dk2 }, line: { type: "none" } });
  s.addText([{ text: "src/config.py  ", options: { bold: true, color: "F4A261" } },
    { text: "fixes paths, seed 42 and one predictions format (row_id, y_true, y_score) for every model",
      options: { color: "FFFFFF" } }],
    { x: 0.85, y: 5.95, w: 11.7, h: 0.6, fontSize: 16, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("RAJGURU (about 45 s): We split the work into eight modules with one owner each, in the order the " +
    "data flows: data and split, imbalance handling, LightGBM, sequence windows, the BiLSTM, evaluation, " +
    "explainability, and the checks with a one-command run. Modules only talk through files whose format is " +
    "fixed in one config file. Every model writes the same three columns, so we can prove automatically that " +
    "every model was scored on exactly the same 56,962 test transactions. Thresholds are chosen on validation; " +
    "the test set is used once.");

  // ------------------------------------------------------------ 5 results
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Presentation" });
  s.addText("82 of 98 frauds caught, only 8 false alarms", { placeholder: "title" });
  speaker(s, "Manya");
  const kpis = [["82 / 98", "test frauds caught", C.accent1], ["8", "false alarms in 56,864 legitimate", C.text1],
    ["15.8", "alerts per 10,000 transactions", C.text1]];
  kpis.forEach(([big, small, color], i) => {
    const y = 1.55 + i * 1.5;
    s.addText(big, { x: 0.6, y, w: 4.2, h: 0.85, fontSize: 48, bold: true, color, fontFace: THEME.headFontFace,
      margin: 0, isTextBox: true });
    s.addText(small, { x: 0.6, y: y + 0.82, w: 4.2, h: 0.4, fontSize: 16, color: "5C677D", margin: 0, isTextBox: true });
  });
  s.addChart(pres.charts.BAR, [{ name: "Test PR-AUC",
    labels: ["LightGBM + class weights", "LightGBM + SMOTE", "LightGBM, no resampling", "LightGBM + undersampling",
      "BiLSTM + class weights"],
    values: [0.885, 0.882, 0.870, 0.781, 0.694] }], {
    x: 5.2, y: 1.45, w: 7.5, h: 4.4, barDir: "bar", catAxisOrientation: "maxMin",
    chartColors: [HEX.accent1, HEX.accent4, HEX.accent4, HEX.accent4, HEX.accent5],
    showTitle: true, title: "Test PR-AUC (higher is better)", titleFontSize: 16, titleColor: HEX.dk2,
    titleFontFace: "+mn-lt", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    dataLabelFontSize: 14, dataLabelColor: HEX.dk2, dataLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, valGridLine: { style: "none" },
    catGridLine: { style: "none" }, catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 14,
    catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false, showLegend: false, barGapWidthPct: 45,
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.2, y: 5.95, w: 7.5, h: 0.6, rectRadius: 0.1,
    fill: { color: HEX.lt2 }, line: { type: "none" } });
  s.addText([{ text: "PaySim wallet data: ", options: { bold: true } },
    { text: "PR-AUC 0.941 · 208 / 258 caught · 19 false alarms" }],
    { x: 5.4, y: 5.95, w: 7.2, h: 0.6, fontSize: 16, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
  s.addNotes("MANYA (about 50 s): The headline result: LightGBM with class weighting catches 82 of the 98 test " +
    "frauds with only 8 false alarms among 56,864 legitimate transactions, about 16 alerts per 10,000. Class " +
    "weighting, SMOTE and no resampling are statistically tied once each threshold is chosen on validation; " +
    "undersampling is clearly worst. The BiLSTM catches almost the same frauds, 81, but with 20 false alarms, " +
    "because without a customer ID its windows mix different cardholders. The same pipeline on PaySim " +
    "digital-wallet data reaches a PR-AUC of 0.941. SHAP explains every alert, which you will see in the demo.");

  // ------------------------------------------------------------ 6 demo transition
  pres.addSection({ title: "Live demo" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Live demo" });
  iconCircle(s, ic.play, 0.8, 0.85, 0.9, HEX.accent1);
  s.addText("Now, the live demo", { x: 0.8, y: 2.0, w: 11.5, h: 1.0, fontSize: 44, bold: true, color: "FFFFFF",
    fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
  s.addText("Each of us shows the module we built, running on the real test data", { x: 0.8, y: 3.0, w: 11.5,
    h: 0.5, fontSize: 20, color: "CADCFC", margin: 0, isTextBox: true });
  const order = [["Data", "Vaibhav"], ["Imbalance", "Siddarthan"], ["LightGBM", "Tejas"], ["Sequences", "Ishansh"],
    ["BiLSTM", "Swati"], ["Live monitor", "Manya"], ["Threshold", "Manya"], ["Why flagged?", "Rajguru"],
    ["Verification", "Kanishq"]];
  order.forEach(([tab, who], i) => {
    const col = i % 5, row = Math.floor(i / 5);
    const x = 0.8 + col * 2.38, y = 4.1 + row * 1.25;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.2, h: 1.0, rectRadius: 0.1,
      fill: { color: "1D3557" }, line: { type: "none" } });
    s.addText(`${i + 1} · ${tab}`, { x: x + 0.15, y: y + 0.1, w: 1.95, h: 0.45, fontSize: 16, bold: true,
      color: "FFFFFF", margin: 0, valign: "middle", isTextBox: true });
    s.addText(who, { x: x + 0.15, y: y + 0.52, w: 1.95, h: 0.35, fontSize: 14, color: "F4A261", margin: 0,
      valign: "middle", isTextBox: true });
  });
  speaker(s, "Manya", true);
  s.addNotes("MANYA (about 10 s): That's the overview. Now we'll switch to the live demo: each of us will show " +
    "the module we built, running on the real test data. Vaibhav starts with the data.\n\n" +
    "SWITCH TO THE BROWSER: http://localhost:8501 (start it beforehand with demo/run_demo.sh).");

  // ------------------------------------------------------------ 7 questions
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Live demo" });
  iconCircle(s, ic.shield, 0.8, 0.85, 0.9, HEX.accent2);
  s.addText("Thank you. Questions?", { x: 0.8, y: 2.3, w: 11.5, h: 1.1, fontSize: 48, bold: true, color: "FFFFFF",
    fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
  s.addText("Every member can answer on the module they built", { x: 0.8, y: 3.45, w: 11.5, h: 0.5, fontSize: 20,
    color: "CADCFC", margin: 0, isTextBox: true });
  team.forEach((name, i) => {
    s.addText(name, { x: 0.8 + (i % 4) * 2.95, y: 5.35 + Math.floor(i / 4) * 0.5, w: 2.9, h: 0.45, fontSize: 14,
      color: "FFFFFF", margin: 0, isTextBox: true });
  });
  s.addNotes("Show this after the demo, during questions. Known limitations to mention if asked: random rather " +
    "than time-based split; no card or customer ID, so BiLSTM windows mix cardholders; PaySim is simulated data; " +
    "only 98 test frauds, so confidence intervals are about 0.12 wide.");

  await pres.writeFile({ fileName: OUT });
  if (applyTheme) await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
