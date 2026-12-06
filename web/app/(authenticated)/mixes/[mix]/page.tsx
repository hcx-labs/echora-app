import { MixView } from "@/components/library/MixesView";

export default async function MixPage({ params }: { params: Promise<{ mix: string }> }) {
  const { mix } = await params;
  return <MixView mixId={decodeURIComponent(mix)} />;
}
