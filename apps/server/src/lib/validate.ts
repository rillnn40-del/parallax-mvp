import { validator } from "hono/validator";
import * as v from "valibot";
import { AppError } from "./errors.ts";

/**
 * Hono JSON body validator backed by Valibot SSoT schemas.
 * Using `hono/validator` exposes typed `json` inputs directly to `hc<AppType>`.
 */
export function jsonValidator<TSchema extends v.GenericSchema>(
  schema: TSchema,
) {
  return validator("json", (value: unknown): v.InferOutput<TSchema> => {
    const parsed = v.safeParse(schema, value);
    if (!parsed.success) {
      const firstIssue = parsed.issues[0];
      const dotPath = firstIssue ? v.getDotPath(firstIssue) : null;
      const rawMessage = firstIssue?.message ?? "Invalid request payload.";
      const message =
        dotPath && dotPath.length > 0 ? `${dotPath}: ${rawMessage}` : rawMessage;
      throw new AppError(400, "VALIDATION_FAILED", message);
    }
    return parsed.output;
  });
}
