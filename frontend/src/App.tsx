import { useEffect, useRef, useState } from "react";
import { Link, NavLink, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ReactNode } from "react";
import "./App.css";

const API = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";
const BRAND = "#C06A45";

type Mode = "text" | "email" | "url" | "image" | "screenshot" | "combined";
type Values = { text: string; url: string; file?: File; image?: File; screenshot?: File };
type RunFn = (mode: Mode, values: Values) => Promise<void>;
type Result = {
  analysis: Record<string, any>;
  risk_assessment: {
    overall_score: number; level: string; contributing_factors: any[];
    modules: Record<string, any>; uncertainty_notes: string[];
    recommendations: string[]; fusion_method?: string;
  };
};
type ModelInfo = { models?: Record<string, any> };
type Metrics = { nlp?: any; url?: any; image?: any; robustness?: any[]; comparisons?: any[]; fusion?: any };
type HistoryItem = { id: number; score: number; level: string; created_at?: string };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      message = body?.error?.message ?? body?.detail?.message ?? message;
    } catch {
      message = `Request failed (${response.status})`;
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}
const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
const pct = (v: unknown): string =>
  typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "-";
const num = (v: unknown): number =>
  typeof v === "number" && Number.isFinite(v) ? v : 0;
const pretty = (value: string): string =>
  value.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

function Icon({ kind }: { kind: string }): React.JSX.Element {
  const common = { width: 22, height: 22, viewBox: "0 0 32 32", fill: "none", stroke: "currentColor", strokeWidth: 1.9, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true as const };
  const paths: Record<string, ReactNode> = {
    image: <><rect x="4" y="5" width="24" height="22" rx="4"/><circle cx="11" cy="12" r="2.2"/><path d="m5 23 7-7 5 5 4-4 6 7"/></>,
    screenshot: <><rect x="4" y="4" width="24" height="24" rx="4"/><path d="M9 11h14M9 16h8M9 21h11"/></>,
    message: <><path d="M5 7a3 3 0 0 1 3-3h16a3 3 0 0 1 3 3v13a3 3 0 0 1-3 3H15l-7 5v-5H8a3 3 0 0 1-3-3z"/><path d="M10 12h12M10 16h8"/></>,
    email: <><rect x="4" y="7" width="24" height="18" rx="4"/><path d="m5 10 11 8 11-8"/></>,
    url: <><path d="M13 19 10 22a5 5 0 0 1-7-7l5-5a5 5 0 0 1 7 0M19 13l3-3a5 5 0 0 1 7 7l-5 5a5 5 0 0 1-7 0M11 16h10"/></>,
    combined: <><circle cx="16" cy="16" r="12"/><path d="M16 4c4 4 4 20 0 24M16 4c-4 4-4 20 0 24M4 16h24"/></>,
  };
  return <svg {...common}>{paths[kind] ?? paths.combined}</svg>;
}

function Art({ kind }: { kind: string }): React.JSX.Element {
  const art: Record<string, ReactNode> = {
    message: (
      <>
        <path d="M24 84C30 46 58 20 98 14c-3 34-24 58-66 72z" fill="#F4EBD8" stroke="#6B553A" strokeWidth="2.5" strokeLinejoin="round" />
        <path d="M26 86 97 16" stroke="#6B553A" strokeWidth="2.5" strokeLinecap="round" />
        <path d="M44 66l14-4M54 54l14-4M64 42l14-4M38 74l8-2" stroke="#B9A27A" strokeWidth="2" strokeLinecap="round" />
        <path d="M14 94q9-9 18 0t18 0t18 0t18 0" fill="none" stroke="#1F4D3A" strokeWidth="2.5" strokeLinecap="round" />
      </>
    ),
    url: (
      <>
        <rect x="16" y="40" width="54" height="30" rx="15" transform="rotate(-28 43 55)" fill="none" stroke="#2F7A6B" strokeWidth="8" />
        <rect x="50" y="36" width="54" height="30" rx="15" transform="rotate(-28 77 51)" fill="none" stroke="#C9A877" strokeWidth="8" />
        <circle cx="20" cy="26" r="3.5" fill="#2F7A6B" />
        <circle cx="104" cy="82" r="3.5" fill="#C06A45" />
        <path d="M20 26h10M94 82h10" stroke="#2F7A6B" strokeWidth="2" strokeLinecap="round" />
      </>
    ),
    email: (
      <>
        <rect x="14" y="30" width="92" height="60" rx="8" fill="#F4EBD8" stroke="#D5C8A8" strokeWidth="2" />
        <path d="m16 34 44 32 44-32" fill="none" stroke="#D5C8A8" strokeWidth="2" />
        <circle cx="60" cy="58" r="24" fill="#A8492B" />
        <circle cx="60" cy="58" r="17" fill="none" stroke="#D98A64" strokeWidth="2" />
        <text x="60" y="67" textAnchor="middle" fontFamily="Fraunces, Georgia, serif" fontSize="26" fontWeight="600" fill="#F6E4D2">C</text>
        <circle cx="82" cy="80" r="4" fill="#A8492B" />
        <circle cx="40" cy="82" r="3" fill="#A8492B" />
      </>
    ),
    image: (
      <>
        <circle cx="52" cy="46" r="28" fill="#FFFDF8" stroke="#8A6A2F" strokeWidth="6" />
        <path d="M32 62l12-14 9 9 7-8 10 13z" fill="#1F4D3A" />
        <circle cx="62" cy="36" r="5" fill="#C06A45" />
        <path d="m73 67 26 26" stroke="#8A6A2F" strokeWidth="11" strokeLinecap="round" />
        <path d="M36 30a22 22 0 0 1 12-8" fill="none" stroke="#FFFFFF" strokeWidth="3" strokeLinecap="round" opacity=".9" />
      </>
    ),
    screenshot: (
      <>
        <rect x="16" y="36" width="88" height="56" rx="8" fill="#1F4D3A" />
        <path d="M16 36h88v-8a6 6 0 0 0-6-6H22a6 6 0 0 0-6 6z" fill="#163A2B" />
        <path d="M30 22l-8 14M48 22l-8 14M66 22l-8 14M84 22l-8 14M102 22l-8 14" stroke="#F6F1E3" strokeWidth="3" />
        <path d="M52 50v28l24-14z" fill="#C06A45" />
      </>
    ),
    combined: (
      <>
        <circle cx="60" cy="56" r="34" fill="#3E7C6B" />
        <path d="M40 40c6-8 16-8 20-2s-2 12-8 12-6 8-14 6-4-12 2-16zM66 62c8-2 14 2 14 10s-6 12-12 8-6-14-2-18z" fill="#9DBE72" />
        <ellipse cx="60" cy="56" rx="34" ry="12" fill="none" stroke="#F6F1E3" strokeWidth="1.5" opacity=".6" />
        <ellipse cx="60" cy="56" rx="50" ry="14" fill="none" stroke="#C06A45" strokeWidth="2.5" transform="rotate(-18 60 56)" strokeDasharray="4 6" />
      </>
    ),
  };
  return (
    <svg className="art" viewBox="0 0 120 100" aria-hidden="true">
      {art[kind] ?? art.combined}
    </svg>
  );
}

function HeroArt(): React.JSX.Element {
  return (
    <svg className="hero-art" viewBox="0 0 460 380" role="img" aria-label="Layered analysis illustration">
      <g className="bob b">
        <polygon points="250,40 410,86 410,214 250,168" fill="#FFFDF8" stroke="#D5C8A8" strokeWidth="2" />
        <text x="288" y="82" transform="rotate(16 288 82)" fontFamily="Inter, sans-serif" fontSize="12" fontWeight="600" fill="#80806F">Text analysis</text>
        <path d="M278 104l108 30M278 122l108 30M278 140l70 20" stroke="#C06A45" strokeWidth="3" strokeLinecap="round" opacity=".8" />
        <path d="M278 114l60 17M278 132l82 23" stroke="#3E8A5F" strokeWidth="3" strokeLinecap="round" opacity=".8" />
      </g>
      <polygon points="30,270 230,340 430,270 230,200" fill="#F1E6D2" stroke="#D5C8A8" strokeWidth="2" />
      <g className="bob a">
        <polygon points="40,226 230,292 420,226 230,160" fill="#E6EBDD" stroke="#C9D3BC" strokeWidth="2" />
        <path d="M90 226C120 160 170 160 200 208S270 258 320 196L360 214 230 262 90 226Z" fill="#3E8A5F" opacity=".92" />
        <path d="M150 218C180 176 220 180 248 212S308 236 340 204L350 214 230 254 150 218Z" fill="#C06A45" opacity=".95" />
        <circle cx="256" cy="226" r="14" fill="#FFFDF8" />
        <path d="m249 226 5 5 10-11" fill="none" stroke="#3E8A5F" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" />
      </g>
      <g className="bob c">
        <rect x="108" y="76" width="92" height="30" rx="6" fill="#3E8A5F" transform="rotate(-12 154 91)" />
        <text x="154" y="96" textAnchor="middle" transform="rotate(-12 154 91)" fontFamily="Inter, sans-serif" fontSize="13" fontWeight="600" fill="#FFFDF8">True/False</text>
      </g>
      <g className="bob d">
        <rect x="32" y="136" width="64" height="28" rx="6" fill="#C06A45" transform="rotate(-8 64 150)" />
        <text x="64" y="155" textAnchor="middle" transform="rotate(-8 64 150)" fontFamily="Inter, sans-serif" fontSize="13" fontWeight="600" fill="#FFFDF8">False</text>
      </g>
      <g className="bob a">
        <rect x="286" y="244" width="52" height="26" rx="6" fill="#3E8A5F" />
        <text x="312" y="262" textAnchor="middle" fontFamily="Inter, sans-serif" fontSize="12" fontWeight="600" fill="#FFFDF8">True</text>
      </g>
      <circle cx="104" cy="278" r="3" fill="#C06A45" />
      <circle cx="118" cy="284" r="3" fill="#3E8A5F" />
      <circle cx="132" cy="290" r="3" fill="#D5C8A8" />
    </svg>
  );
}

function Header(): React.JSX.Element {
  const links: [string, string][] = [
    ["Check", "/analyze"],
    ["Insights", "/insights"],
    ["How", "/about"],
    ["Saved", "/history"],
  ];
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 20);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header className={`site-header ${scrolled ? "scrolled" : ""}`}>
      <div className="header-inner">
        <Link to="/" className="brand" aria-label="Content Check home">
          <span className="brand-mark" aria-hidden="true">CC</span>
          <span className="brand-name">Content Check</span>
        </Link>
        <nav className="primary-nav" aria-label="Main navigation">
          {links.map(([label, path]) => (
            <NavLink key={path} to={path} className={({ isActive }) => (isActive ? "nav-item active" : "nav-item")}>
              {label}
            </NavLink>
          ))}
        </nav>
        <Link to="/analyze" className="header-cta">Run a check</Link>
      </div>
    </header>
  );
}

function Footer(): React.JSX.Element {
  return (
    <footer className="site-footer">
      <div className="container">
        <div className="footer-top">
          <span className="brand">
            <span className="brand-mark" aria-hidden="true">CC</span>
            <span className="brand-name">Content Check</span>
          </span>
          <div className="footer-cols">
            <div>
              <h4>Product</h4>
              <Link to="/analyze">Check</Link>
              <Link to="/history">Saved</Link>
            </div>
            <div>
              <h4>Research</h4>
              <Link to="/insights">Insights</Link>
              <Link to="/about">How it works</Link>
            </div>
          </div>
        </div>
        <div className="footer-base">
          <span>© {new Date().getFullYear()} Content Check</span>
          <span>Private by default.</span>
        </div>
      </div>
    </footer>
  );
}

function Layout({ children }: { children: ReactNode }): React.JSX.Element {
  const location = useLocation();
  useEffect(() => { window.scrollTo({ top: 0, behavior: "instant" }); }, [location.pathname]);

  useEffect(() => {
    const els = Array.from(document.querySelectorAll("[data-reveal]"));
    if (!("IntersectionObserver" in window)) {
      els.forEach((e) => e.classList.add("revealed"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("revealed");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -40px 0px" }
    );
    els.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, [location.pathname]);

  return (
    <div className="app">
      {children}
      <Footer />
    </div>
  );
}

function Hero({ onPrimary }: { onPrimary: () => void }): React.JSX.Element {
  return (
    <section className="hero">
      <div className="hero-inner container">
        <div className="hero-copy">
          <h1 className="hero-title" data-reveal>
            Before you trust it,
            <br />
            <em>check it.</em>
          </h1>
          <div className="hero-actions" data-reveal>
            <button className="btn btn-solid" onClick={onPrimary}>Run a check</button>
            <Link to="/insights" className="link-subtle">See the results</Link>
          </div>
        </div>
        <div className="hero-visual" data-reveal>
          <HeroArt />
        </div>
      </div>
    </section>
  );
}

function Metric({ value, label, note }: { value: number; label: string; note: string }): React.JSX.Element {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    if (typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setShown(value);
      return;
    }
    const start = performance.now();
    const duration = 1000;
    let frame = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      setShown(value * (1 - Math.pow(1 - t, 3)));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value]);
  const display = value > 1 ? Math.round(shown).toString() : `${(shown * 100).toFixed(1)}%`;
  return (
    <div className="metric" data-reveal>
      <span className="metric-value">{display}</span>
      <span className="metric-label">{label}</span>
      <span className="metric-note">{note}</span>
    </div>
  );
}

function Home({ models }: { models: ModelInfo }): React.JSX.Element {
  const navigate = useNavigate();
  const [metrics, setMetrics] = useState<Metrics>({});

  useEffect(() => {
    void fetch("/research_metrics.json")
      .then((r) => (r.ok ? r.json() : {}))
      .then(setMetrics)
      .catch(() => undefined);
  }, []);

  const types: { title: string; hint: string; mode: Mode; art: string }[] = [
    { title: "Message", hint: "Paste any text", mode: "text", art: "message" },
    { title: "Link", hint: "Inspect a URL", mode: "url", art: "url" },
    { title: "Email", hint: "Paste an email", mode: "email", art: "email" },
    { title: "Image", hint: "Upload a photo", mode: "image", art: "image" },
    { title: "Screenshot", hint: "Upload a capture", mode: "screenshot", art: "screenshot" },
    { title: "Everything", hint: "Combine signals", mode: "combined", art: "combined" },
  ];

  const values = Object.values(models.models ?? {});
  const stats = [
    { value: num(metrics.nlp?.calibrated_metrics?.f1_macro), label: "Message F1", note: "Held-out test" },
    { value: num(metrics.url?.f1), label: "URL F1", note: "Domain-grouped" },
    { value: num(metrics.image?.cross_generator?.f1), label: "Unseen image F1", note: "Cross-generator" },
    { value: values.filter((m: any) => m.available).length, label: "Live models", note: "Online now" },
  ];

  return (
    <>
      <Hero onPrimary={() => navigate("/analyze")} />

      <section className="type-section">
        <div className="container">
          <div className="type-grid">
            {types.map((t) => (
              <Link key={t.title} to={`/analyze?mode=${t.mode}`} className="type-card" data-reveal>
                <div className="type-art"><Art kind={t.art} /></div>
                <div className="type-body">
                  <span className="type-name">{t.title}</span>
                  <span className="type-hint">{t.hint}</span>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </section>

      <section className="stats-section">
        <div className="container">
          <div className="stats-head" data-reveal>
            <h2 className="section-title">Measured, not promised.</h2>
            <Link to="/insights" className="link-light">Full report</Link>
          </div>
          <div className="metric-grid">
            {stats.map((s) => <Metric key={s.label} value={s.value} label={s.label} note={s.note} />)}
          </div>
        </div>
      </section>

      <section className="cta-section">
        <div className="container">
          <div className="cta-card" data-reveal>
            <div className="cta-copy">
              <h2 className="section-title">Got something suspicious?</h2>
              <Link to="/analyze" className="btn btn-solid">Start a check</Link>
            </div>
            <div className="cta-art"><Art kind="combined" /></div>
          </div>
        </div>
      </section>
    </>
  );
}

function UploadField({ title, file, onFile }: { title: string; file?: File; onFile: (file?: File) => void }): React.JSX.Element {
  const input = useRef<HTMLInputElement>(null);
  const [preview, setPreview] = useState("");
  useEffect(() => {
    if (!file) { setPreview(""); return; }
    const objectUrl = URL.createObjectURL(file);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  return (
    <div className="field">
      <label className="field-label">{title}</label>
      <button
        className="dropzone"
        type="button"
        onClick={() => input.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); onFile(e.dataTransfer.files[0]); }}
      >
        <input
          ref={input}
          type="file"
          accept="image/png,image/jpeg,image/webp,image/gif"
          hidden
          onChange={(e) => onFile(e.target.files?.[0])}
        />
        {file ? (
          <>
            <span className="file-preview"><img src={preview} alt="Selected image preview" /></span>
            <strong>{file.name}</strong>
            <small>{(file.size / 1024 / 1024).toFixed(2)} MB</small>
          </>
        ) : (
          <>
            <span className="upload-icon" aria-hidden="true">+</span>
            <strong>Drop an image or browse</strong>
            <small>PNG, JPEG, WebP, GIF - 15 MB max</small>
          </>
        )}
      </button>
    </div>
  );
}

function Analyze({ run, busy }: { run: RunFn; busy: boolean }): React.JSX.Element {
  const params = new URLSearchParams(useLocation().search);
  const [mode, setMode] = useState<Mode>((params.get("mode") as Mode) || "combined");
  const [text, setText] = useState("");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState<File>();
  const [screenshot, setScreenshot] = useState<File>();
  const [error, setError] = useState("");
  const fileMode = mode === "image" || mode === "screenshot";

  const validate = (selected: File | undefined, set: (f: File) => void) => {
    if (!selected) return;
    setError("");
    if (!selected.type.startsWith("image/")) {
      setError("Choose a PNG, JPEG, WebP or GIF image.");
      return;
    }
    if (selected.size > 15 * 1024 * 1024) {
      setError("Larger than the 15 MB limit.");
      return;
    }
    set(selected);
  };

  const submit = async () => {
    setError("");
    if ((mode === "text" || mode === "email") && !text.trim()) return setError("Add some text to continue.");
    if (mode === "url" && !url.trim()) return setError("Enter a URL to continue.");
    if (url.trim()) {
      try {
        const parsed = new URL(url.trim());
        if (parsed.protocol !== "http:" && parsed.protocol !== "https:") throw new Error();
      } catch {
        return setError("Enter a valid http or https URL.");
      }
    }
    if (fileMode && !file) return setError("Choose an image to continue.");
    if (mode === "combined" && !text.trim() && !url.trim() && !file && !screenshot)
      return setError("Add at least one item.");

    await run(mode, {
      text, url, file,
      image: mode === "image" || mode === "combined" ? file : undefined,
      screenshot: mode === "combined" ? screenshot : mode === "screenshot" ? file : undefined,
    });
  };

  const label = mode === "combined" ? "Everything" : mode === "text" ? "Message" : mode === "url" ? "URL" : pretty(mode);
  const artKind = mode === "text" ? "message" : mode;

  return (
    <main className="page">
      <div className="container page-inner">
        <div className="page-head" data-reveal>
          <h1 className="page-title">What are we checking?</h1>
        </div>

        <div className="analyze-layout">
          <aside className="mode-rail" aria-label="Input type">
            {([
              ["combined", "Everything"],
              ["image", "Image"],
              ["screenshot", "Screenshot"],
              ["text", "Message"],
              ["email", "Email"],
              ["url", "URL"],
            ] as [Mode, string][]).map(([key, name]) => (
              <button
                key={key}
                className={mode === key ? "mode-item selected" : "mode-item"}
                onClick={() => { setMode(key); setError(""); }}
                aria-pressed={mode === key}
              >
                <Icon kind={key === "text" ? "message" : key} />
                <span>{name}</span>
              </button>
            ))}
          </aside>

          <section className="analyzer" aria-label={`${label} form`}>
            <div className="analyzer-head">
              <h2 className="analyzer-title">{label}</h2>
              <div className="analyzer-art"><Art kind={artKind} /></div>
            </div>

            {(mode === "text" || mode === "email" || mode === "combined") && (
              <div className="field">
                <label className="field-label">{mode === "email" ? "Email" : "Message"}</label>
                <textarea
                  value={text}
                  maxLength={20000}
                  onChange={(e) => setText(e.target.value)}
                  placeholder={mode === "email" ? "From: ...\nSubject: ...\n\nPaste the email here" : "Paste text here"}
                  rows={7}
                />
              </div>
            )}

            {(mode === "url" || mode === "combined") && (
              <div className="field">
                <label className="field-label">URL</label>
                <input
                  type="url"
                  inputMode="url"
                  value={url}
                  maxLength={8000}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://example.com"
                />
              </div>
            )}

            {fileMode && (
              <UploadField
                title={mode === "image" ? "Image" : "Screenshot"}
                file={file}
                onFile={(f) => validate(f, setFile)}
              />
            )}

            {mode === "combined" && (
              <div className="upload-pair">
                <UploadField title="Image" file={file} onFile={(f) => validate(f, setFile)} />
                <UploadField title="Screenshot" file={screenshot} onFile={(f) => validate(f, setScreenshot)} />
              </div>
            )}

            {error && <div role="alert" className="error-box">{error}</div>}

            {busy && (
              <div className="loading-box" role="status">
                <span className="loader-mark" />
                <strong>Analyzing</strong>
              </div>
            )}

            <div className="submit-row">
              <button className="btn btn-solid" onClick={submit} disabled={busy}>
                {busy ? "Checking..." : "Run check"}
              </button>
            </div>
          </section>
        </div>

        <p className="privacy-note" data-reveal>
          <strong>Private by default.</strong> Nothing is stored unless you save it.
        </p>
      </div>
    </main>
  );
}

const levelClass = (level: string): string => level.toLowerCase().replace(/ /g, "-");

function ScoreGauge({ score, level }: { score: number; level: string }): React.JSX.Element {
  const value = Math.max(0, Math.min(100, score));
  const segments = ["#3E8A5F", "#9DB86B", "#E0B24F", "#C06A45", "#8E2F22"];
  const angle = Math.PI - (value / 100) * Math.PI;
  const pointerX = 220 + Math.cos(angle) * 150;
  const pointerY = 210 - Math.sin(angle) * 150;
  return (
    <div className="score-card" data-reveal>
      <div className="score-gauge-wrap">
        <svg className="risk-gauge" viewBox="0 0 440 240" role="img" aria-label={`Risk score ${Math.round(value)} out of 100`}>
          <path d="M36 210 A184 184 0 0 1 404 210" pathLength="100" fill="none" stroke="#E3D8BF" strokeWidth="20" />
          {segments.map((color, i) => (
            <path
              key={i}
              d="M36 210 A184 184 0 0 1 404 210"
              pathLength="100"
              fill="none"
              stroke={color}
              strokeWidth="20"
              strokeDasharray="17.4 82.6"
              strokeDashoffset={`${-i * 20}`}
            />
          ))}
          <line x1="220" y1="210" x2={pointerX} y2={pointerY} stroke="#1F4D3A" strokeWidth="4" strokeLinecap="round" />
          <circle cx="220" cy="210" r="9" fill="#1F4D3A" />
          <circle cx="220" cy="210" r="3.5" fill="#FFFDF8" />
          <text x="220" y="148" textAnchor="middle" className="gauge-score">{Math.round(value)}</text>
          <text x="220" y="178" textAnchor="middle" className="gauge-scale">Risk score / 100</text>
        </svg>
      </div>
      <div className="score-meta">
        <span className={`risk-badge ${levelClass(level)}`}>
          <i aria-hidden="true" />
          {level}
        </span>
      </div>
    </div>
  );
}

function ProbabilityBar({ label, value, inverse = false }: { label: string; value: number; inverse?: boolean }): React.JSX.Element {
  return (
    <div className="probability">
      <div className="probability-head">
        <span>{label}</span>
        <strong>{pct(value)}</strong>
      </div>
      <div className="bar-track">
        <i
          className={inverse ? "bar-fill bar-neutral" : "bar-fill"}
          style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }}
        />
      </div>
    </div>
  );
}

function Factors({ factors }: { factors: any[] }): React.JSX.Element {
  if (!factors?.length) return <p className="muted">No factors returned.</p>;
  return (
    <ol className="factor-list">
      {factors.slice(0, 8).map((f, i) => (
        <li key={`${f.module}-${i}`}>
          <span className="factor-rank">{String(i + 1).padStart(2, "0")}</span>
          <div className="factor-body">
            <strong>{pretty(f.module ?? f.type ?? "Signal")}</strong>
            <small>{f.reason ?? `${pct(f.probability)} signal`}</small>
          </div>
          <span className="factor-value">{Math.round(num(f.weighted_points ?? f.contribution ?? f.probability * 100))}</span>
        </li>
      ))}
    </ol>
  );
}

function ResultCard({ title, eyebrow, children, className = "" }: {
  title: string; eyebrow: string; children: ReactNode; className?: string;
}): React.JSX.Element {
  return (
    <section className={`result-module ${className}`} data-reveal>
      <p className="eyebrow">{eyebrow}</p>
      <h3>{title}</h3>
      <div className="module-body">{children}</div>
    </section>
  );
}

function highlightText(text: string, spans: any[]): ReactNode {
  if (!text) return <span>Message text is not included in the response.</span>;
  const ranges = spans
    .map((item: any) => ({ start: num(item.start), end: num(item.end) }))
    .filter((r: any) => r.end > r.start && r.start >= 0 && r.end <= text.length)
    .sort((a: any, b: any) => a.start - b.start);
  if (!ranges.length) return text;
  const output: ReactNode[] = [];
  let end = 0;
  ranges.forEach((r: any, i: number) => {
    if (r.start < end) return;
    if (r.start > end) output.push(text.slice(end, r.start));
    output.push(<mark key={i}>{text.slice(r.start, r.end)}</mark>);
    end = r.end;
  });
  if (end < text.length) output.push(text.slice(end));
  return output;
}

function SignalList({ signals }: { signals?: any[] }): React.JSX.Element | null {
  if (!signals?.length) return null;
  return (
    <ul className="signal-list">
      {signals.slice(0, 6).map((s: any, i: number) => (
        <li key={i}>
          <strong>{pretty(s.type ?? "Signal")}</strong>
          <span>{s.reason ?? s.label ?? "Signal detected."}</span>
        </li>
      ))}
    </ul>
  );
}

function Results({
  result, media, messageText, onClear, saved, save, removeSaved,
}: {
  result: Result; media?: string; messageText?: string; onClear: () => void;
  saved: HistoryItem[]; save: () => Promise<void>; removeSaved: (id: number) => Promise<void>;
}): React.JSX.Element {
  const a = result.analysis ?? {};
  const risk = result.risk_assessment;
  const screenshot = a.screenshot;
  const image = a.image ?? screenshot?.image_assessments?.[0];
  const scam = a.text ?? screenshot?.message_assessment;
  const url = a.url ?? screenshot?.urls?.[0]?.assessment;
  const forensic = a.forensics ?? screenshot?.forensics;
  const [blend, setBlend] = useState(68);
  const [notice, setNotice] = useState("");

  const summary = `Overall risk: ${Math.round(risk.overall_score)}/100 (${risk.level}). ${risk.recommendations?.[0] ?? "Review the detected signals before acting."}`;

  const copy = async () => {
    try { await navigator.clipboard.writeText(summary); setNotice("Summary copied."); }
    catch { setNotice("Clipboard unavailable."); }
  };

  const pdf = async () => {
    try {
      const response = await fetch(`${API}/report/pdf`, json({ result }));
      if (!response.ok) throw new Error("Could not create the PDF.");
      const blob = await response.blob();
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "content-risk-report.pdf";
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (e) { setNotice(e instanceof Error ? e.message : "PDF download failed."); }
  };

  const saveCurrent = async () => {
    try { await save(); setNotice("Saved."); }
    catch (e) { setNotice(e instanceof Error ? e.message : "Could not save."); }
  };

  return (
    <main className="page">
      <div className="container page-inner">
        <div className="result-top" data-reveal>
          <h1 className="page-title">Review the signals.</h1>
          <span className="local-chip">Not a certification</span>
        </div>

        <ScoreGauge score={risk.overall_score} level={risk.level} />

        <div className="result-actions" data-reveal>
          <button className="btn btn-solid" onClick={pdf}>Download PDF</button>
          <button className="btn btn-ghost" onClick={copy}>Copy summary</button>
          <button className="btn btn-ghost" onClick={saveCurrent}>Save</button>
          <button className="link-subtle" onClick={onClear}>Check another</button>
        </div>

        {notice && <p className="toast" role="status">{notice}</p>}

        {saved.length > 0 && (
          <section className="saved-inline">
            <strong>Saved</strong>
            {saved.map((item) => (
              <span key={item.id}>
                #{item.id} - {item.level}
                <button onClick={() => void removeSaved(item.id)}>Delete</button>
              </span>
            ))}
          </section>
        )}

        <div className="result-grid">
          {scam && (
            <ResultCard eyebrow="Message" title="Scam signals">
              <ProbabilityBar label="Scam probability" value={num(scam.scam_probability)} />
              <p className="category-line">Category <strong>{pretty(scam.category ?? "unknown")}</strong></p>
              <div className="message-quote">
                {highlightText(scam.text ?? messageText ?? "", scam.highlights ?? scam.signals ?? [])}
              </div>
              <SignalList signals={scam.signals} />
            </ResultCard>
          )}

          {url && (
            <ResultCard eyebrow="URL" title="Link structure">
              <ProbabilityBar label="Phishing risk" value={num(url.phishing_probability)} />
              <p className="code-url">{url.normalized_url ?? "Submitted URL"}</p>
              <div className="chip-list">
                {(url.factors ?? []).map((f: any, i: number) => (
                  <span className="factor-chip" key={i}>
                    {typeof f === "string" ? f : f.label ?? f.reason ?? f.feature}
                  </span>
                ))}
              </div>
              {url.warnings?.map((w: string, i: number) => <p className="warning" key={i}>{w}</p>)}
            </ResultCard>
          )}

          {image && (
            <ResultCard eyebrow="Image" title="Authenticity estimate">
              <ProbabilityBar label="AI-generated" value={num(image.ai_probability)} />
              <ProbabilityBar label="Real" value={num(image.real_probability)} inverse />
              <p className="category-line">
                {image.assessment ?? "Assessment unavailable"} - {image.confidence_level ?? "n/a"} confidence
              </p>
              {media && image.heatmap_png_base64 && (
                <div className="heatmap-view">
                  <img src={media} alt="Original uploaded image" />
                  <img
                    className="heatmap-overlay"
                    style={{ opacity: blend / 100 }}
                    src={`data:image/png;base64,${image.heatmap_png_base64}`}
                    alt="Model attention heatmap overlay"
                  />
                  <label>
                    Heatmap overlay
                    <input
                      type="range"
                      min="0"
                      max="100"
                      value={blend}
                      onChange={(e) => setBlend(+e.target.value)}
                      aria-label="Heatmap overlay opacity"
                    />
                  </label>
                </div>
              )}
              {image.warnings?.map((w: string, i: number) => <p className="warning" key={i}>{w}</p>)}
            </ResultCard>
          )}

          {forensic && (
            <ResultCard eyebrow="Edit signals" title="Manipulation indicators">
              <ProbabilityBar label="Indicative score" value={num(forensic.manipulation_score)} />
              <p className="caveat">Indicative only, not proof of editing.</p>
              <SignalList signals={forensic.indicators} />
              {forensic.heatmap_png_base64 && (
                <img
                  className="forensic-image"
                  src={`data:image/png;base64,${forensic.heatmap_png_base64}`}
                  alt="Manipulation indicator overlay"
                />
              )}
            </ResultCard>
          )}

          {screenshot && (
            <ResultCard eyebrow="Screenshot" title="Extracted content">
              <div className="ocr-block">
                <p>{screenshot.ocr?.text || "No readable text found."}</p>
                <small>OCR confidence {pct(screenshot.ocr?.average_confidence)}</small>
              </div>
              <SignalList signals={screenshot.warnings?.map((reason: string) => ({ reason }))} />
            </ResultCard>
          )}

          <ResultCard eyebrow="Why" title="Top factors" className="why-card">
            <Factors factors={risk.contributing_factors} />
          </ResultCard>

          <ResultCard eyebrow="Next" title="What to do">
            <ul className="recommendations">
              {(risk.recommendations ?? []).map((r: string, i: number) => <li key={i}>{r}</li>)}
            </ul>
          </ResultCard>

          <ResultCard eyebrow="Limits" title="Keep in mind">
            <ul className="uncertainty">
              {(risk.uncertainty_notes ?? []).map((r: string, i: number) => <li key={i}>{r}</li>)}
            </ul>
          </ResultCard>
        </div>
      </div>
    </main>
  );
}

function ConfusionMatrix({ title, labels, matrix }: { title: string; labels: string[]; matrix?: number[][] }): React.JSX.Element {
  if (!matrix || matrix.length !== 2 || matrix.some((row) => row.length !== 2)) {
    return <article className="matrix-card"><h3>{title}</h3><p className="muted">Unavailable.</p></article>;
  }
  return (
    <article className="matrix-card" data-reveal>
      <h3>{title}</h3>
      <div className="table-scroll">
        <table className="matrix-table">
          <thead>
            <tr>
              <th>Actual / Predicted</th>
              {labels.map((l) => <th key={l}>{l}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, index) => (
              <tr key={labels[index]}>
                <th scope="row">{labels[index]}</th>
                {row.map((value, cell) => <td key={cell}>{value.toLocaleString()}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </article>
  );
}

function Insights({ metrics, models }: { metrics: Metrics; models: ModelInfo }): React.JSX.Element {
  const image = metrics.image ?? {};
  const inDist = image.in_distribution ?? {};
  const cross = image.cross_generator ?? {};
  const nlp = metrics.nlp ?? {};
  const url = metrics.url ?? {};

  const modelRows = [
    { name: "Message", f1: num(nlp?.calibrated_metrics?.f1_macro), auc: num(nlp?.calibrated_metrics?.roc_auc) },
    { name: "URL", f1: num(url?.f1), auc: num(url?.roc_auc) },
    { name: "Image - seen generators", f1: num(inDist.f1), auc: num(inDist.roc_auc) },
    { name: "Image - unseen generator", f1: num(cross.f1), auc: num(cross.roc_auc) },
  ].filter((x) => x.f1 || x.auc);

  const robustness = (metrics.robustness ?? [])
    .filter((x: any) => x.subset === "cross_generator")
    .map((x: any) => ({ name: pretty(x.operation), f1: +(Number(x.f1) * 100).toFixed(1) }));

  return (
    <main className="page">
      <div className="container page-inner">
        <div className="page-head" data-reveal>
          <h1 className="page-title">What the tests show.</h1>
        </div>

        <section className="chart-panel" data-reveal>
          <div className="chart-heading">
            <h2>Model performance</h2>
            <span className="chart-unit">F1 / ROC-AUC</span>
          </div>
          <div className="performance-list">
            {modelRows.map((m) => (
              <div className="performance-row" key={m.name}>
                <div className="performance-label">
                  <strong>{m.name}</strong>
                  <span>F1 <b>{pct(m.f1)}</b> - AUC <b>{pct(m.auc)}</b></span>
                </div>
                <div className="performance-tracks">
                  <i className="performance-f1" style={{ width: Math.max(0, Math.min(100, m.f1 * 100)) + "%" }} />
                  <i className="performance-auc" style={{ width: Math.max(0, Math.min(100, m.auc * 100)) + "%" }} />
                </div>
              </div>
            ))}
          </div>
          <div className="performance-legend">
            <span>F1</span>
            <span>ROC-AUC</span>
          </div>
        </section>

        <section className="chart-panel" data-reveal>
          <div className="chart-heading">
            <h2>Robustness</h2>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={robustness} margin={{ top: 16, right: 24, left: 0, bottom: 45 }}>
                <CartesianGrid stroke="#E3D8BF" vertical={false} />
                <XAxis dataKey="name" interval={0} angle={-16} textAnchor="end" height={65} tick={{ fill: "#4D5446", fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fill: "#80806F", fontSize: 12 }} />
                <Tooltip
                  formatter={(v: any) => `${v}%`}
                  contentStyle={{ background: "#FFFDF8", border: "1px solid #E3D8BF", borderRadius: 12, color: "#22291F" }}
                />
                <Line dataKey="f1" name="F1 (%)" stroke={BRAND} strokeWidth={3} dot={{ r: 5, fill: "#1F4D3A", stroke: "#FFFDF8", strokeWidth: 2 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="matrix-section">
          <div className="matrix-grid">
            <ConfusionMatrix title="Message" labels={["Legit", "Scam"]} matrix={nlp?.calibrated_metrics?.confusion_matrix} />
            <ConfusionMatrix title="URL" labels={["Legit", "Phishing"]} matrix={url?.confusion_matrix} />
            <ConfusionMatrix title="Image - seen generators" labels={["Real", "AI"]} matrix={inDist?.confusion_matrix} />
            <ConfusionMatrix title="Image - unseen generator" labels={["Real", "AI"]} matrix={cross?.confusion_matrix} />
          </div>
        </section>

        <section className="model-table-wrap" data-reveal>
          <h2>Models</h2>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Component</th>
                  <th>Version</th>
                  <th>Status</th>
                  <th>Limitation</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(models.models ?? {}).map(([key, m]: [string, any]) => (
                  <tr key={key}>
                    <td>{pretty(key)}</td>
                    <td>{m.version ?? "Local"}</td>
                    <td>
                      <span className={m.available ? "status available" : "status"}>
                        {m.available ? "Ready" : "Offline"}
                      </span>
                    </td>
                    <td>{m.limitations?.[0] ?? "Probabilistic estimate."}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </main>
  );
}

function About(): React.JSX.Element {
  const stages = [
    { n: "01", title: "Accept", art: "message" },
    { n: "02", title: "Extract", art: "screenshot" },
    { n: "03", title: "Analyze", art: "image" },
    { n: "04", title: "Explain", art: "combined" },
  ];
  return (
    <main className="page">
      <div className="container page-inner">
        <div className="page-head" data-reveal>
          <h1 className="page-title">Many signals, one view.</h1>
        </div>

        <section className="architecture" data-reveal>
          <svg viewBox="0 0 1000 340" role="img" aria-labelledby="arch-title">
            <title id="arch-title">System architecture</title>
            <defs>
              <marker id="arrow" markerWidth="10" markerHeight="10" refX="6" refY="3" orient="auto">
                <path d="M0 0 6 3 0 6" fill="none" stroke="#B9A988" strokeWidth="1.6" />
              </marker>
            </defs>
            {[
              [30, 40, 190, 62, "TEXT / URL / IMAGE"],
              [270, 40, 190, 62, "EXTRACT"],
              [510, 40, 190, 62, "MODELS"],
              [750, 40, 210, 62, "EXPLAIN"],
              [270, 210, 190, 62, "COMBINE RISK"],
              [510, 210, 190, 62, "ADVICE"],
              [750, 210, 210, 62, "YOU DECIDE"],
            ].map(([x, y, w, h, label], i) => (
              <g key={i}>
                <rect
                  x={x} y={y} width={w} height={h} rx="16"
                  fill={i === 0 ? "#1F4D3A" : i === 3 ? BRAND : "#FFFDF8"}
                  stroke={i === 0 || i === 3 ? "none" : "#E3D8BF"} strokeWidth="1.5"
                />
                <text
                  x={Number(x) + Number(w) / 2}
                  y={Number(y) + 37}
                  textAnchor="middle"
                  fill={i === 0 || i === 3 ? "#FFFDF8" : "#1F4D3A"}
                  fontSize="12" fontWeight="700" letterSpacing="1.4"
                >
                  {label}
                </text>
              </g>
            ))}
            <path
              d="M220 71h50m190 0h50m190 0h50M855 102v58h-490v50m195-50v50m195-50v50"
              stroke="#B9A988" strokeWidth="1.6" fill="none" markerEnd="url(#arrow)"
            />
            <path d="M460 241h50m190 0h50" stroke="#B9A988" strokeWidth="1.6" fill="none" markerEnd="url(#arrow)" />
          </svg>
        </section>

        <section className="section-block">
          <h2 className="section-title">Pipeline</h2>
          <div className="method-grid">
            {stages.map((m) => (
              <article className="method-card" key={m.n} data-reveal>
                <div className="method-art"><Art kind={m.art} /></div>
                <div className="method-body">
                  <span className="method-num">{m.n}</span>
                  <h3>{m.title}</h3>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="stack-section" data-reveal>
          <h2 className="section-title">Stack</h2>
          <div className="stack-list">
            <span>React</span>
            <span>TypeScript</span>
            <span>Vite</span>
            <span>FastAPI</span>
            <span>scikit-learn</span>
            <span>PyTorch</span>
          </div>
        </section>

        <section className="ethics" data-reveal>
          <h2>
            AI-assisted risk assessment.
            <br />
            <em>Not</em> a legal or forensic certification.
          </h2>
          <Link className="link-light" to="/insights">Read the limitations</Link>
        </section>
      </div>
    </main>
  );
}

function History({ items, remove }: { items: HistoryItem[]; remove: (id: number) => Promise<void> }): React.JSX.Element {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState<number>();

  return (
    <main className="page">
      <div className="container page-inner">
        <div className="page-head" data-reveal>
          <h1 className="page-title">Your saved checks.</h1>
        </div>

        {error && <div role="alert" className="error-box">{error}</div>}

        {items.length === 0 ? (
          <div className="empty-state" data-reveal>
            <div className="empty-art"><Art kind="email" /></div>
            <h2>Nothing saved yet.</h2>
            <Link className="btn btn-solid" to="/analyze">Start a check</Link>
          </div>
        ) : (
          <div className="history-list">
            {items.map((item) => (
              <article key={item.id} data-reveal>
                <span className="history-id">#{item.id}</span>
                <span className="history-level">{item.level}</span>
                <span className="history-score">{item.score}<small>/100</small></span>
                <button
                  disabled={busy === item.id}
                  className="btn btn-ghost btn-sm"
                  onClick={async () => {
                    setBusy(item.id);
                    try { await remove(item.id); }
                    catch (e) { setError(e instanceof Error ? e.message : "Could not delete."); }
                    finally { setBusy(undefined); }
                  }}
                >
                  {busy === item.id ? "Deleting..." : "Delete"}
                </button>
              </article>
            ))}
          </div>
        )}
      </div>
    </main>
  );
}

export function App(): React.JSX.Element {
  const [result, setResult] = useState<Result>();
  const [resultMedia, setResultMedia] = useState<string>();
  const [resultText, setResultText] = useState("");
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState("");
  const [models, setModels] = useState<ModelInfo>({});
  const [metrics, setMetrics] = useState<Metrics>({});
  const [saved, setSaved] = useState<HistoryItem[]>([]);
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    void request<ModelInfo>("/models")
      .then(setModels)
      .catch(() => setToast("Analysis service is offline."));
    void fetch("/research_metrics.json")
      .then((r) => (r.ok ? r.json() : {}))
      .then(setMetrics)
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (location.state?.result) {
      setResult(location.state.result as Result);
      setResultMedia(location.state.media as string | undefined);
    }
  }, [location.state]);

  const run: RunFn = async (mode, values) => {
    setBusy(true);
    setToast("");
    try {
      let path = "";
      let init: RequestInit;
      if (mode === "text") { path = "/analyze/text"; init = json({ text: values.text }); }
      else if (mode === "email") { path = "/analyze/email"; init = json({ text: values.text }); }
      else if (mode === "url") { path = "/analyze/url"; init = json({ url: values.url }); }
      else if (mode === "image" || mode === "screenshot") {
        if (!values.file) throw new Error("Choose an image first.");
        path = `/analyze/${mode}`;
        const data = new FormData();
        data.append("file", values.file);
        init = { method: "POST", body: data };
      } else {
        path = "/analyze/combined";
        const data = new FormData();
        if (values.text.trim()) data.append("text", values.text);
        if (values.url.trim()) data.append("url", values.url);
        if (values.image) data.append("image", values.image);
        if (values.screenshot) data.append("screenshot", values.screenshot);
        init = { method: "POST", body: data };
      }
      const response = await request<Result>(path, init);
      const media = values.image ? URL.createObjectURL(values.image) : undefined;
      setResult(response);
      setResultText(values.text);
      setResultMedia(media);
      navigate("/results", { state: { result: response, media } });
    } catch (e) {
      setToast(e instanceof Error ? e.message : "Analysis could not be completed.");
    } finally {
      setBusy(false);
    }
  };

  const save = async () => {
    if (!result) throw new Error("No analysis to save.");
    const response = await request<any>("/history", json({ save: true, result }));
    setSaved((rows) => [
      { id: response.id, score: Math.round(result.risk_assessment.overall_score), level: result.risk_assessment.level },
      ...rows.filter((x) => x.id !== response.id),
    ]);
  };

  const removeSaved = async (id: number) => {
    await request(`/history/${id}`, { method: "DELETE" });
    setSaved((rows) => rows.filter((x) => x.id !== id));
  };

  const clear = () => {
    setResult(undefined);
    setResultMedia(undefined);
    setResultText("");
    navigate("/analyze");
  };

  const resultsEl = result ? (
    <Results
      result={result} media={resultMedia} messageText={resultText}
      onClear={clear} saved={saved} save={save} removeSaved={removeSaved}
    />
  ) : (
    <div className="page">
      <div className="container page-inner">
        <div className="empty-state">
          <h1>No result yet.</h1>
          <Link to="/analyze" className="btn btn-solid">Start a check</Link>
        </div>
      </div>
    </div>
  );

  return (
    <Layout>
      <Header />
      {toast && (
        <div className="global-toast" role="status">
          <span>{toast}</span>
          <button onClick={() => setToast("")} aria-label="Dismiss message">×</button>
        </div>
      )}
      <Routes>
        <Route path="/" element={<Home models={models} />} />
        <Route path="/analyze" element={<Analyze run={run} busy={busy} />} />
        <Route path="/results" element={resultsEl} />
        <Route path="/insights" element={<Insights metrics={metrics} models={models} />} />
        <Route path="/about" element={<About />} />
        <Route path="/history" element={<History items={saved} remove={removeSaved} />} />
        <Route
          path="*"
          element={
            <div className="page">
              <div className="container page-inner">
                <div className="empty-state">
                  <h1>Page not found.</h1>
                  <Link className="btn btn-solid" to="/">Back home</Link>
                </div>
              </div>
            </div>
          }
        />
      </Routes>
    </Layout>
  );
}
