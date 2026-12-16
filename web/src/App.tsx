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
  // A ringed planet, the same as public/favicon.svg.
  return (
    <svg viewBox="0 0 32 32" className="h-7 w-7" aria-hidden>
      <defs>
        <radialGradient id="logo-planet" cx="0.35" cy="0.3" r="0.8">
          <stop offset="0" stopColor="#f8cb75" />
          <stop offset="1" stopColor="#c9781c" />
        </radialGradient>
      </defs>
      <circle cx="16" cy="16" r="15.5" fill="#0b0f1c" />
      <circle cx="7" cy="8" r="0.9" fill="#e8ebf4" />
      <circle cx="25" cy="6.5" r="0.7" fill="#e8ebf4" />
      <circle cx="26" cy="24" r="0.8" fill="#b4bbcf" />
      <circle cx="6" cy="23" r="0.6" fill="#b4bbcf" />
      <g transform="rotate(-22 16 16)">
        <ellipse cx="16" cy="16" rx="12" ry="3.6" fill="none" stroke="#5ad1e6" strokeWidth="1.6" />
        <circle cx="16" cy="16" r="6.6" fill="url(#logo-planet)" />
        <path d="M4 16 A12 3.6 0 0 0 28 16" fill="none" stroke="#5ad1e6" strokeWidth="1.6" />
      </g>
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
