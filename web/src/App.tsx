import { useQuery } from "@tanstack/react-query";
import { NavLink, Route, Routes } from "react-router-dom";
import { api } from "./lib/api";
import Anomalies from "./pages/Anomalies";
import ImagePage from "./pages/ImagePage";
import ImagesPage from "./pages/ImagesPage";
import Insights from "./pages/Insights";
import MapPage from "./pages/MapPage";
import ObjectPage from "./pages/ObjectPage";
import Overview from "./pages/Overview";
import TryIt from "./pages/TryIt";

const NAV = [
  { to: "/", label: "Overview", end: true },
  { to: "/anomalies", label: "Anomalies" },
  { to: "/map", label: "Embedding map", short: "Map" },
  { to: "/images", label: "Full images", short: "Images" },
  { to: "/try", label: "Try it" },
  { to: "/insights", label: "Model insights", short: "Insights" },
];

function Logo() {
  // A telescope, the same as public/favicon.svg.
  return (
    <svg viewBox="0 0 32 32" className="h-7 w-7" aria-hidden>
      <defs>
        <linearGradient id="logo-tube" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#f8cb75" />
          <stop offset="1" stopColor="#c9781c" />
        </linearGradient>
      </defs>
      <circle cx="16" cy="16" r="15.5" fill="#0b0f1c" />
      <circle cx="8" cy="7" r="0.9" fill="#e8ebf4" />
      <circle cx="25" cy="25" r="0.7" fill="#b4bbcf" />
      <circle cx="14" cy="5" r="0.6" fill="#b4bbcf" />
      <path d="M27.5 5.5 l0.6 1.4 1.4 0.6 -1.4 0.6 -0.6 1.4 -0.6 -1.4 -1.4 -0.6 1.4 -0.6 z" fill="#5ad1e6" />
      <g stroke="#b4bbcf" strokeWidth="1.5" strokeLinecap="round">
        <line x1="15" y1="18" x2="10" y2="27" />
        <line x1="15" y1="18" x2="15.5" y2="28" />
        <line x1="15" y1="18" x2="20.5" y2="27" />
      </g>
      <g transform="rotate(-32 15 16)">
        <rect x="4" y="14" width="3" height="3.4" rx="0.6" fill="#7d869f" />
        <rect x="6.5" y="12.8" width="13" height="5.8" rx="1.2" fill="url(#logo-tube)" />
        <rect x="19" y="11.6" width="5.5" height="8.2" rx="1.2" fill="url(#logo-tube)" />
        <rect x="24" y="12.2" width="1.6" height="7" rx="0.8" fill="#5ad1e6" />
      </g>
      <circle cx="15" cy="17.5" r="1.6" fill="#e8ebf4" />
    </svg>
  );
}

export default function App() {
  const overview = useQuery({ queryKey: ["overview"], queryFn: api.overview });
  const source = overview.data?.source ?? "simulated";
  return (
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-30 border-b border-space-700/60 bg-space-950/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-2 px-5 py-3">
          <NavLink to="/" className="flex items-center gap-2.5">
            <Logo />
            <span className="text-[15px] font-semibold tracking-tight">Roman Anomaly Explorer</span>
          </NavLink>
          <nav className="-mx-2 flex w-full gap-0.5 overflow-x-auto [scrollbar-width:none] sm:mx-0 sm:w-auto sm:flex-1 sm:gap-1">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  `whitespace-nowrap rounded-sm px-2.5 py-1.5 text-sm transition-colors ${
                    isActive
                      ? "bg-space-800 text-ink-100"
                      : "text-ink-500 hover:bg-space-850 hover:text-ink-300"
                  }`
                }
              >
                {"short" in n ? (
                  <>
                    <span className="sm:hidden">{n.short}</span>
                    <span className="hidden sm:inline">{n.label}</span>
                  </>
                ) : (
                  n.label
                )}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto w-full max-w-7xl flex-1 px-5 py-8">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/anomalies" element={<Anomalies />} />
          <Route path="/object/:gid" element={<ObjectPage />} />
          <Route path="/map" element={<MapPage />} />
          <Route path="/images" element={<ImagesPage />} />
          <Route path="/images/:id" element={<ImagePage />} />
          <Route path="/try" element={<TryIt />} />
          <Route path="/insights" element={<Insights />} />
          <Route path="*" element={<p className="text-ink-500">Page not found.</p>} />
        </Routes>
      </main>
      <footer className="border-t border-space-800 py-5 text-center text-xs text-ink-500">
        <span className="text-ink-300">Nancy Grace Roman Anomaly Explorer</span> ·{" "}
        {source === "real"
          ? "Real Roman WFI images from MAST, scored by models trained on simulation."
          : "Simulated Roman Wide-Area Survey (OpenUniverse 2024)."}{" "}
        Rankings are suggestions for a closer look, not discoveries.
      </footer>
    </div>
  );
}
