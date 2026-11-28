(() => {
  const setTheme = (theme) => {
    document.documentElement.classList.toggle("quarto-dark", theme === "dark");
    document.documentElement.classList.toggle("quarto-light", theme !== "dark");
  };

  const preview = new URLSearchParams(window.location.search).get("theme");
  setTheme(preview === "dark" || (!preview && window.matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light");
  window.addEventListener("message", (event) => {
    if (
      event.source !== window.parent ||
      event.origin !== window.location.origin ||
      event.data?.type !== "site-theme"
    ) {
      return;
    }
    setTheme(event.data.theme);
  });
})();
