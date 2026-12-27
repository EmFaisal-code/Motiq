import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";

export type AppLanguage = "en" | "id";

const LANGUAGE_STORAGE_KEY = "motiq.language";

export const CREATOR_NAME = "Em Faisal";
export const CREATOR_TIKTOK_URL = "https://www.tiktok.com/@em.n.ef";
export const CREATOR_DONATE_URL = "https://sociabuzz.com/emef/tribe";
export const MOTIQ_GITHUB_URL = "https://github.com/EmFaisal-code/Motiq";
export const MOTIQ_RELEASES_URL = "https://github.com/EmFaisal-code/Motiq/releases";

interface I18nContextValue {
  lang: AppLanguage;
  setLang: (lang: AppLanguage) => void;
  toggleLang: () => void;
  tx: (en: string, id: string) => string;
}

const I18nContext = createContext<I18nContextValue>({
  lang: "en",
  setLang: () => {},
  toggleLang: () => {},
  tx: (en) => en,
});

function readStoredLanguage(): AppLanguage {
  try {
    const saved = window.localStorage.getItem(LANGUAGE_STORAGE_KEY);
    if (saved === "id" || saved === "en") return saved;
  } catch {
    // ignore storage errors
  }
  return "en";
}

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<AppLanguage>(readStoredLanguage);

  const setLang = useCallback((next: AppLanguage) => {
    setLangState(next);
    try {
      window.localStorage.setItem(LANGUAGE_STORAGE_KEY, next);
    } catch {
      // ignore storage errors
    }
  }, []);

  const toggleLang = useCallback(() => {
    setLangState((prev) => {
      const next: AppLanguage = prev === "en" ? "id" : "en";
      try {
        window.localStorage.setItem(LANGUAGE_STORAGE_KEY, next);
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }, []);

  const tx = useCallback(
    (en: string, id: string) => (lang === "id" ? id : en),
    [lang]
  );

  const value = useMemo(
    () => ({ lang, setLang, toggleLang, tx }),
    [lang, setLang, toggleLang, tx]
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}
