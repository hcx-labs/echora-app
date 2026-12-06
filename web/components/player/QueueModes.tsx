"use client";

import { Repeat, Repeat1, Shuffle } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "../ui/button";
import { usePlayer } from "./PlayerProvider";

const on =
  "text-primary hover:text-primary after:absolute after:bottom-0.5 after:left-1/2 after:size-1 after:-translate-x-1/2 after:rounded-full after:bg-primary";

/** Shuffle and repeat toggles; the dot under an icon says it is on. */
export function ShuffleButton({
  className,
  size = "icon-sm",
}: {
  className?: string;
  size?: "icon-sm" | "icon";
}) {
  const player = usePlayer();
  return (
    <Button
      variant="ghost"
      size={size}
      className={cn("relative", player.shuffle && on, className)}
      onClick={player.toggleShuffle}
      aria-pressed={player.shuffle}
      aria-label="Shuffle"
      title={player.shuffle ? "Shuffle on" : "Shuffle off"}
    >
      <Shuffle />
    </Button>
  );
}

export function RepeatButton({
  className,
  size = "icon-sm",
}: {
  className?: string;
  size?: "icon-sm" | "icon";
}) {
  const player = usePlayer();
  const label =
    player.repeat === "one"
      ? "Repeat this song"
      : player.repeat === "all"
        ? "Repeat queue"
        : "Repeat off";
  return (
    <Button
      variant="ghost"
      size={size}
      className={cn("relative", player.repeat !== "off" && on, className)}
      onClick={player.cycleRepeat}
      aria-pressed={player.repeat !== "off"}
      aria-label={`Repeat: ${label}`}
      title={label}
    >
      {player.repeat === "one" ? <Repeat1 /> : <Repeat />}
    </Button>
  );
}
