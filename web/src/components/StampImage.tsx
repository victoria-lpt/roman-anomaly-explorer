import { useQuery } from "@tanstack/react-query";
import { api, type Stretch } from "../lib/api";

/** A cutout image. The server renders PNGs; the static demo draws them in the browser. */
export default function StampImage({
  gid,
  stretch = "asinh",
  size = 128,
  className = "",
  alt,
}: {
  gid: number;
  stretch?: Stretch;
  size?: number;
  className?: string;
  alt?: string;
}) {
  const q = useQuery({
    queryKey: ["stamp", gid, stretch, size],
    queryFn: () => api.image(gid, stretch, size),
    staleTime: Infinity,
  });
  if (!q.data) return <div className={`${className} bg-space-900`} aria-label={alt} />;
  return <img src={q.data} alt={alt ?? `Cutout ${gid}`} width={size} height={size} className={className} />;
}
