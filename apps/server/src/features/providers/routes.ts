import {
  CreateProviderInputSchema,
  ModelSlotSchema,
  ProbeProviderInputSchema,
  UpdateModelSlotInputSchema,
  UpdateProviderInputSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import { AppError } from "../../lib/errors.ts";
import { jsonValidator } from "../../lib/validate.ts";
import {
  type ProviderServiceDeps,
  bindSlot,
  createProvider,
  deleteProvider,
  getEffectiveArchivistSlot,
  listProviders,
  listSlots,
  probeProvider,
  updateProvider,
} from "./service.ts";

export function createProviderRoutes(deps: ProviderServiceDeps) {
  return new Hono()
    .get("/", (c) => {
      return c.json(
        {
          providers: listProviders(deps.db),
          slots: listSlots(deps.db),
          effectiveArchivistSlot: getEffectiveArchivistSlot(deps.db),
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .post("/", jsonValidator(CreateProviderInputSchema), async (c) => {
      const input = c.req.valid("json");
      const created = await createProvider(deps, input);
      return c.json(created, 201);
    })
    .patch("/:id", jsonValidator(UpdateProviderInputSchema), async (c) => {
      const providerId = c.req.param("id");
      const input = c.req.valid("json");
      const updated = await updateProvider(deps, providerId, input);
      return c.json(updated, 200);
    })
    .delete("/:id", (c) => {
      const providerId = c.req.param("id");
      deleteProvider(deps.db, providerId);
      return c.body(null, 204);
    })
    .put(
      "/slots/:slot",
      jsonValidator(UpdateModelSlotInputSchema),
      (c) => {
        const slotParse = v.safeParse(ModelSlotSchema, c.req.param("slot"));
        if (!slotParse.success) {
          throw new AppError(400, "VALIDATION_FAILED", "Invalid model slot name.");
        }
        const input = c.req.valid("json");
        const updated = bindSlot(deps.db, slotParse.output, input);
        return c.json(updated, 200);
      },
    )
    .post("/probe", jsonValidator(ProbeProviderInputSchema), async (c) => {
      const input = c.req.valid("json");
      const result = await probeProvider(deps, input, c.req.raw.signal);
      return c.json(result, 200);
    });
}
