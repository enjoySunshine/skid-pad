import Ajv from "ajv";
import { describe, it, expect } from "vitest";

import { Vec2 } from "../../common/Vec2";
import { BoxShape } from "../../collision/shape/BoxShape";
import { FrictionJoint } from "../../dynamics/joint/FrictionJoint";
import { World } from "../../dynamics/World";
import { Body } from "../../dynamics/Body";

import { Serializer } from "../index";

import schema from "../schema.json";

const dt = 1 / 30;

function buildWorld(maxForce = 8, maxTorque = 2) {
  const world = new World({ gravity: new Vec2(0, 0) });

  // static brake body, no fixtures
  const brake = world.createBody({ position: new Vec2(0, 0) });

  // dynamic skateboard: half extents 0.4, density 1
  const board = world.createBody({
    type: "dynamic",
    position: new Vec2(0, 0),
    angle: 0,
    linearVelocity: new Vec2(4, -1),
    angularVelocity: 2,
  });
  board.createFixture(new BoxShape(0.4, 0.4), 1);

  // brake connects both local origins
  world.createJoint(
    new FrictionJoint({
      bodyA: brake,
      bodyB: board,
      localAnchorA: new Vec2(0, 0),
      localAnchorB: new Vec2(0, 0),
      maxForce,
      maxTorque,
    }),
  );

  return { world, board };
}

function stateOf(board: Body) {
  const p = board.getPosition();
  const v = board.getLinearVelocity();
  return {
    x: p.x,
    y: p.y,
    vx: v.x,
    vy: v.y,
    angle: board.getAngle(),
    w: board.getAngularVelocity(),
  };
}

function dynamicBodyOf(world: World): Body {
  for (let b = world.getBodyList(); b; b = b.getNext()) {
    if (b.isDynamic()) return b;
  }
  throw new Error("no dynamic body");
}

describe("FrictionJoint serialization", function (): void {
  it("matches the reference trajectory without saving", function (): void {
    const { world, board } = buildWorld();

    world.step(dt);
    let s = stateOf(board);
    expect(s.x).toBeCloseTo(0.1333333333333333, 14);
    expect(s.y).toBeCloseTo(-0.03333333333333333, 14);
    expect(s.vx).toBeCloseTo(4, 14);
    expect(s.vy).toBeCloseTo(-1, 14);
    expect(s.angle).toBeCloseTo(0.03411458333333335, 14);
    expect(s.w).toBeCloseTo(1.0234375, 14);

    world.step(dt);
    s = stateOf(board);
    expect(s.x).toBeCloseTo(0.2531924652757593, 14);
    expect(s.y).toBeCloseTo(-0.06329811631893982, 14);
    expect(s.vx).toBeCloseTo(3.595773958272778, 14);
    expect(s.vy).toBeCloseTo(-0.8989434895681946, 14);
    expect(s.angle).toBeCloseTo(0.03567708333333338, 14);
    expect(s.w).toBeCloseTo(0.04687500000000089, 14);

    world.step(dt);
    world.step(dt);
    world.step(dt);
    s = stateOf(board);
    expect(s.x).toBeCloseTo(0.5319246527575927, 14);
    expect(s.y).toBeCloseTo(-0.1329811631893982, 14);
    expect(s.vx).toBeCloseTo(2.383095833091113, 14);
    expect(s.vy).toBeCloseTo(-0.5957739582727783, 14);
    expect(s.angle).toBeCloseTo(0.03567708333333338, 14);
    expect(s.w).toBe(0);
  });

  it("keeps the same trajectory after a save/load round-trip", function (): void {
    // reference run, no serialization
    const ref = buildWorld();
    const refStates: ReturnType<typeof stateOf>[] = [];
    for (let i = 0; i < 5; i++) {
      ref.world.step(dt);
      refStates.push(stateOf(ref.board));
    }

    // save at the end of the first step, read back, keep stepping
    const { world, board } = buildWorld();
    world.step(dt);

    const json = Serializer.toJson(world);
    const world2 = Serializer.fromJson(json);
    const board2 = dynamicBodyOf(world2);

    // the record must not change the board's mass
    expect(board2.getMass()).toBe(0.6400000000000001);

    for (let i = 1; i < 5; i++) {
      world2.step(dt);
      const s = stateOf(board2);
      // every step after loading must coincide with the reference run,
      // translation included
      expect(s.x).toBe(refStates[i].x);
      expect(s.y).toBe(refStates[i].y);
      expect(s.vx).toBe(refStates[i].vx);
      expect(s.vy).toBe(refStates[i].vy);
      expect(s.angle).toBe(refStates[i].angle);
      expect(s.w).toBe(refStates[i].w);
    }

    // explicit check of the reported values: first step after loading
    // (step 2 overall) and the fourth step after loading (step 5 overall)
    const world3 = Serializer.fromJson(Serializer.toJson(world));
    const board3 = dynamicBodyOf(world3);
    world3.step(dt);
    let s = stateOf(board3);
    expect(s.vx).toBeCloseTo(3.595773958272778, 14);
    expect(s.vy).toBeCloseTo(-0.8989434895681946, 14);
    expect(s.x).toBeCloseTo(0.2531924652757593, 14);
    expect(s.y).toBeCloseTo(-0.06329811631893982, 14);

    world3.step(dt);
    world3.step(dt);
    world3.step(dt);
    s = stateOf(board3);
    expect(s.x).toBeCloseTo(0.5319246527575927, 14);
    expect(s.y).toBeCloseTo(-0.1329811631893982, 14);
    expect(s.vx).toBeCloseTo(2.383095833091113, 14);
    expect(s.vy).toBeCloseTo(-0.5957739582727783, 14);
    expect(s.w).toBe(0);
  });

  it("applies no linear friction when maxForce is zero", function (): void {
    for (const save of [false, true]) {
      const { world, board } = buildWorld(0, 2);
      let w = world;
      let b = board;
      w.step(dt);
      if (save) {
        w = Serializer.fromJson(Serializer.toJson(w));
        b = dynamicBodyOf(w);
      }
      w.step(dt);
      const s = stateOf(b);
      expect(s.vx).toBe(4);
      expect(s.vy).toBe(-1);
      // angular friction still applies
      expect(s.w).toBeCloseTo(0.04687500000000089, 14);
      expect(b.getMass()).toBe(0.6400000000000001);
    }
  });

  it("produces a record that passes schema validation", function (): void {
    const ajv = new Ajv();
    const validate = ajv.compile(schema);

    const { world } = buildWorld();
    world.step(dt);

    const json = Serializer.toJson(world);
    const valid = validate(json);
    expect(valid, JSON.stringify(validate.errors)).toBe(true);

    // the record carries maxForce and maxTorque
    const jointRecord = json.find((e: any) => e.type === "friction-joint") as any;
    expect(jointRecord.maxForce).toBe(8);
    expect(jointRecord.maxTorque).toBe(2);
  });
});
