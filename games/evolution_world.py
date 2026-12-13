"""A small, self-contained evolutionary ecosystem. Run: python games/evolution_world.py"""

from __future__ import annotations

import math
import random
import tkinter as tk
from dataclasses import dataclass

WIDTH, HEIGHT, HUD = 1000, 650, 132
KINDS = ("grazer", "hunter", "scavenger")
COLORS = {"grazer": "#81d67a", "hunter": "#ef7575", "scavenger": "#e8bd70"}
START = {"grazer": 45, "hunter": 12, "scavenger": 14}
LIMITS = {"grazer": 140, "hunter": 50, "scavenger": 60}


@dataclass
class Creature:
    kind: str
    x: float
    y: float
    speed: float
    sight: float
    efficiency: float
    energy: float = 75
    age: int = 0
    generation: int = 1
    cooldown: int = 0
    heading: float = 0


class World:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.tick = 0
        self.births = 0
        self.creatures: list[Creature] = []
        self.plants: list[tuple[float, float]] = []
        self.remains: list[tuple[float, float, int]] = []
        for kind, number in START.items():
            for _ in range(number):
                self.creatures.append(self.new_creature(kind))
        for _ in range(130):
            self.plants.append(self.point())

    def point(self) -> tuple[float, float]:
        return self.rng.uniform(12, WIDTH - 12), self.rng.uniform(12, HEIGHT - 12)

    def new_creature(self, kind: str, parent: Creature | None = None) -> Creature:
        x, y = self.point() if parent is None else (
            max(8, min(WIDTH - 8, parent.x + self.rng.uniform(-15, 15))),
            max(8, min(HEIGHT - 8, parent.y + self.rng.uniform(-15, 15))),
        )
        def trait(value: float, lower: float, upper: float, change: float) -> float:
            return max(lower, min(upper, value + self.rng.gauss(0, change)))
        base = {"grazer": 2.2, "hunter": 2.7, "scavenger": 2.35}[kind]
        return Creature(
            kind, x, y,
            trait(parent.speed if parent else base, 0.8, 4.7, 0.16),
            trait(parent.sight if parent else 95, 30, 200, 8),
            trait(parent.efficiency if parent else 1, 0.55, 1.55, 0.055),
            energy=46 if parent else 75,
            generation=parent.generation + 1 if parent else 1,
            heading=self.rng.uniform(-math.pi, math.pi),
            cooldown=35 if parent else 0,
        )

    @staticmethod
    def nearest(x: float, y: float, items, radius: float, coords=lambda item: item):
        best, distance = None, radius * radius
        for item in items:
            px, py = coords(item)
            d = (x - px) ** 2 + (y - py) ** 2
            if d < distance:
                best, distance = item, d
        return best, math.sqrt(distance)

    def step(self):
        self.tick += 1
        if self.tick % 3 == 0 and len(self.plants) < 230:
            self.plants.append(self.point())
        self.remains = [(x, y, ttl - 1) for x, y, ttl in self.remains if ttl > 1]
        newborns = []
        dead = set()
        for creature in list(self.creatures):
            if id(creature) in dead:
                continue
            creature.age += 1
            creature.cooldown = max(0, creature.cooldown - 1)
            creature.energy -= (0.105 + creature.speed * 0.055 + creature.sight * 0.0007) / creature.efficiency
            if creature.kind == "grazer":
                target, distance = self.nearest(creature.x, creature.y, self.plants, creature.sight)
                threats = [c for c in self.creatures if c.kind == "hunter" and id(c) not in dead]
                threat, danger = self.nearest(creature.x, creature.y, threats, 55, lambda c: (c.x, c.y))
                if threat:
                    angle = math.atan2(creature.y - threat.y, creature.x - threat.x)
                else:
                    angle = math.atan2(target[1] - creature.y, target[0] - creature.x) if target else None
            elif creature.kind == "hunter":
                prey = [c for c in self.creatures if c.kind == "grazer" and id(c) not in dead]
                target, distance = self.nearest(creature.x, creature.y, prey, creature.sight, lambda c: (c.x, c.y))
                angle = math.atan2(target.y - creature.y, target.x - creature.x) if target else None
            else:
                target, distance = self.nearest(creature.x, creature.y, self.remains, creature.sight,
                                                lambda item: item[:2])
                angle = math.atan2(target[1] - creature.y, target[0] - creature.x) if target else None
            if angle is None:
                if self.rng.random() < 0.055:
                    creature.heading += self.rng.uniform(-1.3, 1.3)
                angle = creature.heading
            creature.heading = angle
            creature.x = max(7, min(WIDTH - 7, creature.x + math.cos(angle) * creature.speed))
            creature.y = max(7, min(HEIGHT - 7, creature.y + math.sin(angle) * creature.speed))

            if creature.kind == "grazer":
                meal, distance = self.nearest(creature.x, creature.y, self.plants, 8)
                if meal is not None:
                    self.plants.remove(meal)
                    creature.energy = min(150, creature.energy + 21 * creature.efficiency)
            elif creature.kind == "hunter":
                meal, distance = self.nearest(creature.x, creature.y,
                    [c for c in self.creatures if c.kind == "grazer" and id(c) not in dead],
                    9, lambda c: (c.x, c.y))
                if meal is not None:
                    dead.add(id(meal))
                    self.remains.append((meal.x, meal.y, 160))
                    creature.energy = min(150, creature.energy + 46 * creature.efficiency)
            else:
                meal, distance = self.nearest(creature.x, creature.y, self.remains, 9,
                                              lambda item: item[:2])
                if meal is not None:
                    self.remains.remove(meal)
                    creature.energy = min(150, creature.energy + 32 * creature.efficiency)

            if creature.energy >= 110 and creature.cooldown == 0 and creature.age > 65:
                if sum(c.kind == creature.kind for c in self.creatures) < LIMITS[creature.kind]:
                    creature.energy -= 48
                    creature.cooldown = 100
                    newborns.append(self.new_creature(creature.kind, creature))
                    self.births += 1
            if creature.energy <= 0 or creature.age > 2400:
                dead.add(id(creature))
                if creature.kind != "grazer":
                    self.remains.append((creature.x, creature.y, 130))
        self.creatures = [c for c in self.creatures if id(c) not in dead] + newborns
        # A rare arrival prevents permanent extinction without overriding selection.
        if self.tick % 450 == 0:
            for kind in KINDS:
                if not any(c.kind == kind for c in self.creatures):
                    self.creatures.extend(self.new_creature(kind) for _ in range(3))


class Game:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Evolution World · three species")
        self.root.configure(bg="#101b22")
        self.canvas = tk.Canvas(self.root, width=WIDTH, height=HEIGHT + HUD,
                                bg="#14242a", highlightthickness=0)
        self.canvas.pack()
        self.world = World()
        self.paused = False
        self.rate = 2
        self.root.bind("<space>", lambda _: self.toggle())
        self.root.bind("<r>", lambda _: self.reset())
        self.root.bind("<plus>", lambda _: self.change_rate(1))
        self.root.bind("<equal>", lambda _: self.change_rate(1))
        self.root.bind("<minus>", lambda _: self.change_rate(-1))
        self.root.bind("<Button-1>", self.add_plants)
        self.frame()

    def toggle(self):
        self.paused = not self.paused

    def reset(self):
        self.world = World()

    def change_rate(self, amount):
        self.rate = max(1, min(10, self.rate + amount))

    def add_plants(self, event):
        if event.y >= HEIGHT:
            return
        for _ in range(15):
            x = max(5, min(WIDTH - 5, event.x + self.world.rng.gauss(0, 25)))
            y = max(5, min(HEIGHT - 5, event.y + self.world.rng.gauss(0, 25)))
            self.world.plants.append((x, y))

    def frame(self):
        if not self.paused:
            for _ in range(self.rate):
                self.world.step()
        cv, world = self.canvas, self.world
        cv.delete("all")
        for x, y in world.plants:
            cv.create_oval(x-2, y-2, x+2, y+2, fill="#4caa68", outline="")
        for x, y, ttl in world.remains:
            cv.create_oval(x-3, y-3, x+3, y+3, fill="#a17a76", outline="")
        for c in world.creatures:
            r = 5 if c.kind == "grazer" else 7
            color = COLORS[c.kind]
            if c.kind == "hunter":
                tip = (c.x + math.cos(c.heading)*10, c.y + math.sin(c.heading)*10)
                cv.create_polygon(tip, (c.x + math.cos(c.heading+2.4)*r, c.y + math.sin(c.heading+2.4)*r),
                                  (c.x + math.cos(c.heading-2.4)*r, c.y + math.sin(c.heading-2.4)*r),
                                  fill=color, outline="#ffd4b7")
            else:
                cv.create_oval(c.x-r, c.y-r, c.x+r, c.y+r, fill=color,
                               outline="#f6e1ad" if c.kind == "scavenger" else "")
        cv.create_rectangle(0, HEIGHT, WIDTH, HEIGHT+HUD, fill="#101b22", outline="")
        cv.create_text(20, HEIGHT+18, anchor="w", text="EVOLUTION WORLD", fill="#e4eee8",
                       font=("Helvetica", 17, "bold"))
        cv.create_text(20, HEIGHT+49, anchor="w",
                       text=f"Day {world.tick // 60 + 1}   ·   Births {world.births}   ·   Plants {len(world.plants)}   ·   Speed {self.rate}x" +
                            ("   ·   PAUSED" if self.paused else ""), fill="#a8c3bc", font=("Helvetica", 11))
        for index, kind in enumerate(KINDS):
            members = [c for c in world.creatures if c.kind == kind]
            x = 25 + index * 330
            avg = lambda name: sum(getattr(c, name) for c in members) / len(members) if members else 0
            cv.create_text(x, HEIGHT+79, anchor="w", text=f"● {kind.title()}  {len(members)}",
                           fill=COLORS[kind], font=("Helvetica", 13, "bold"))
            cv.create_text(x, HEIGHT+101, anchor="w",
                           text=f"Speed {avg('speed'):.1f}  Sight {avg('sight'):.0f}  Efficiency {avg('efficiency'):.2f}  Gen {avg('generation'):.1f}",
                           fill="#b4c9c4", font=("Helvetica", 10))
        cv.create_text(WIDTH-18, HEIGHT+18, anchor="e", text="SPACE pause  ·  R reset  ·  +/- speed  ·  CLICK plant",
                       fill="#94afa9", font=("Helvetica", 10))
        self.root.after(33, self.frame)


if __name__ == "__main__":
    Game().root.mainloop()
