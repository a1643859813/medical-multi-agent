// The engineering workbench remains available without mixing its UI or storage into patient chat.
if (import.meta.env.DEV && new URLSearchParams(location.search).get("phone") === "1") {
  void import("./patient/phone-preview");
} else if (location.pathname.replace(/\/$/, "") === "/workbench") {
  document.title = "知脉 · 医疗问答工作台";
  void import("./main");
} else {
  void import("./patient/Patient").then(page => page.mount());
}
