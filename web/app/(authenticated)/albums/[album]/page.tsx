import AlbumView from "@/components/library/AlbumView";

export default async function AlbumPage({ params }: { params: Promise<{ album: string }> }) {
  const { album } = await params;
  return <AlbumView albumId={decodeURIComponent(album)} />;
}
