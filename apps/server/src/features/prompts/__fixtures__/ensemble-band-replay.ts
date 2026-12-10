import type {
  CharacterDto,
  LorebookDto,
  LorebookEntryDto,
  MessageNodeDto,
  SessionSummaryDto,
  UserPersonaDto,
} from "@parallax/shared";

function padCjk(seed: string, targetChars: number): string {
  if (seed.length >= targetChars) {
    return seed.slice(0, targetChars);
  }
  const filler =
    "春日东京街区的排练室、电车通勤路线、乐器行与日常打工细节记录，用于模拟真实群像设定条目的词元体量。";
  let out = seed;
  while (out.length < targetChars) {
    out += filler;
  }
  return out.slice(0, targetChars);
}

function makeReplayEntry(
  overrides: Partial<LorebookEntryDto> & {
    readonly id: string;
    readonly uid: string;
    readonly name: string;
    readonly insertionOrder: number;
    readonly content: string;
  },
): LorebookEntryDto {
  return {
    lorebookId: "lbk_replay_ensemble",
    keys: [],
    secondaryKeys: [],
    enabled: true,
    constant: false,
    selective: true,
    selectiveLogic: 0,
    useRegex: true,
    caseSensitive: false,
    matchWholeWords: false,
    preventRecursion: true,
    excludeRecursion: true,
    position: "before_char",
    depth: 4,
    sticky: 0,
    createdAtMs: 1_700_000_000_000 + Number(overrides.uid || "0"),
    updatedAtMs: 1_700_000_000_000 + Number(overrides.uid || "0"),
    ...overrides,
  };
}

export const REPLAY_IDS = Object.freeze({
  sessionId: "sess_replay_ensemble",
  characterId: "char_replay_ensemble",
  personaId: "pers_replay_user",
  lorebookId: "lbk_replay_ensemble",
  worldAtmosphere: "lbe_replay_world",
  roleHeader: "lbe_replay_roles_open",
  roleFooter: "lbe_replay_roles_close",
  protagonist: "lbe_replay_protagonist",
  rival: "lbe_replay_rival",
  supportingCast: "lbe_replay_others",
  bandHistory: "lbe_replay_history",
  districtChiyoda: "lbe_replay_chiyoda",
  districtShinjuku: "lbe_replay_shinjuku",
  districtKita: "lbe_replay_kita",
  shortNumeric27: "lbe_replay_num27",
  shortNumeric486: "lbe_replay_num486",
  shortAsciiDub: "lbe_replay_dub",
  metacharBand: "lbe_replay_metachar",
});

/**
 * Sanitized, copyright-free synthetic fixture mirroring the empirical topology
 * and CJK byte-scale of a 59-entry SillyTavern embedded ensemble lorebook
 * (constant XML wrapper pair `order=5/29`, protagonist `order=6`, rival `order=7`,
 * ensemble sheet `order=30`, districts `order=2`, `useRegex=true` on all entries).
 */
export function buildEnsembleReplayBook(options?: {
  readonly tokenBudget?: number;
  readonly scanDepth?: number;
}): LorebookDto {
  const entries: LorebookEntryDto[] = [
    makeReplayEntry({
      id: REPLAY_IDS.worldAtmosphere,
      uid: "0",
      name: "世界氛围",
      constant: true,
      insertionOrder: 1,
      depth: 0,
      content: `${padCjk("<world>\n【时间与地域】2020年春，东京。旧乐队STARDUST已于前年解散。", 2_900)}\n</world>`,
    }),
    makeReplayEntry({
      id: REPLAY_IDS.roleHeader,
      uid: "6",
      name: "标签头",
      constant: true,
      insertionOrder: 5,
      preventRecursion: false,
      excludeRecursion: false,
      content: `${padCjk("<人物使用约定>\n条目中的初始状态仅作基线，后续变化以当前对话为准。", 485)}\n<roles>`,
    }),
    makeReplayEntry({
      id: REPLAY_IDS.roleFooter,
      uid: "29",
      name: "标签尾",
      constant: true,
      insertionOrder: 29,
      content: "</roles>",
    }),
    makeReplayEntry({
      id: REPLAY_IDS.protagonist,
      uid: "3",
      name: "白川凛音",
      keys: ["凛音", "白川", "客服"],
      insertionOrder: 6,
      content: `${padCjk("<白川凛音>\n羽川学园高一B班特待生，前STARDUST键盘手，现于赤川与父亲合住并兼职客服接线。", 2_135)}\n</白川凛音>`,
    }),
    makeReplayEntry({
      id: REPLAY_IDS.rival,
      uid: "4",
      name: "黑崎绫",
      keys: ["黑崎", "小绫"],
      insertionOrder: 7,
      content: `${padCjk("<黑崎绫>\n月丘女校高一A班学生，前STARDUST贝斯手，常用温和问候试探旧同伴近况。", 2_245)}\n</黑崎绫>`,
    }),
    makeReplayEntry({
      id: REPLAY_IDS.supportingCast,
      uid: "19",
      name: "其他关联人物",
      keys: ["白川家主", "外祖父", "凛音父亲"],
      insertionOrder: 30,
      content: `${padCjk("<other>\n白川家主：白川集团掌权者，凛音的外祖父。另含其余十八位家长与行业配角资料。", 2_770)}\n</other>`,
    }),
    makeReplayEntry({
      id: REPLAY_IDS.bandHistory,
      uid: "33",
      name: "STARDUST历史",
      keys: ["STARDUST", "夏夜星轨"],
      insertionOrder: 32,
      preventRecursion: false,
      excludeRecursion: false,
      content: padCjk("<history>\nSTARDUST：已解散，2019年初夏成立并举行首演，雨夜散伙。", 257),
    }),
    makeReplayEntry({
      id: REPLAY_IDS.districtChiyoda,
      uid: "38",
      name: "世界场景 千代田",
      keys: ["千代田", "月丘女校"],
      insertionOrder: 2,
      depth: 0,
      content: padCjk("<千代田>\n月丘女校坐落于坡道高处，附近有乐器街与旧书街。", 659),
    }),
    makeReplayEntry({
      id: REPLAY_IDS.districtShinjuku,
      uid: "40",
      name: "世界场景 新宿",
      keys: ["新宿", "羽川学园"],
      insertionOrder: 2,
      depth: 0,
      content: padCjk("<新宿>\n羽川学园与写字楼商圈分布在不同街区，下班人流密集。", 723),
    }),
    makeReplayEntry({
      id: REPLAY_IDS.districtKita,
      uid: "41",
      name: "世界场景 北区",
      keys: ["北区", "赤川"],
      insertionOrder: 2,
      depth: 0,
      content: padCjk("<北区>\n赤川车站周边为普通廉租公寓与社区超市，晚八点后熟食打折。", 677),
    }),
    makeReplayEntry({
      id: REPLAY_IDS.shortNumeric27,
      uid: "20",
      name: "短键角色27",
      keys: ["27", "南野葵"],
      insertionOrder: 17,
      content: padCjk("<南野葵>\n独自赴京备考的主唱，性格倔强。", 420),
    }),
    makeReplayEntry({
      id: REPLAY_IDS.shortNumeric486,
      uid: "17",
      name: "短键角色486",
      keys: ["486", "星见昴"],
      insertionOrder: 19,
      content: padCjk("<星见昴>\n艺校表演科一年级鼓手。", 420),
    }),
    makeReplayEntry({
      id: REPLAY_IDS.shortAsciiDub,
      uid: "21",
      name: "世界场景 涩谷",
      keys: ["涩谷", "dub"],
      insertionOrder: 2,
      depth: 0,
      content: padCjk("<涩谷>\n大型演艺场馆 dub LIVE 位于中央街附近。", 420),
    }),
    makeReplayEntry({
      id: REPLAY_IDS.metacharBand,
      uid: "48",
      name: "Pastel*Chords",
      keys: ["Pastel*Chords"],
      insertionOrder: 3,
      depth: 0,
      content: "<band>\n事务所旗下的五人偶像乐队。\n</band>",
    }),
  ];

  return {
    id: REPLAY_IDS.lorebookId,
    name: "Replay_Ensemble_Book",
    description: "Sanitized Golden Replay ensemble fixture",
    characterId: REPLAY_IDS.characterId,
    sourceKind: "embedded",
    scanDepth: options?.scanDepth ?? 8,
    tokenBudget: options?.tokenBudget ?? 12_288,
    recursiveScanning: false,
    enabled: true,
    entries,
    version: 1,
    createdAtMs: 1_700_000_000_000,
    updatedAtMs: 1_700_000_000_000,
  };
}

export function buildEnsembleReplayCharacter(): CharacterDto {
  return {
    id: REPLAY_IDS.characterId,
    name: "星尘乐队物语",
    description: "",
    personality: "",
    scenario: "{{user}}是白川凛音的青梅竹马。",
    firstMes: "# 开启你的乐队物语",
    alternateGreetings: ["<user>在赤川站台遇见了白川凛音。"],
    mesExample: "",
    creatorNotes: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    tags: [],
    creator: "",
    characterVersion: "",
    specVersion: "v2",
    hasAvatar: false,
    avatarUrl: null,
    embeddedBookEntryCount: 14,
    embeddedBook: null,
    version: 1,
    createdAtMs: 1_700_000_000_000,
    updatedAtMs: 1_700_000_000_000,
  };
}

export function buildEnsembleReplayPersona(): UserPersonaDto {
  return {
    id: REPLAY_IDS.personaId,
    name: "Alex",
    description: "一位少女",
    isDefault: false,
    version: 1,
    createdAtMs: 1_700_000_000_000,
    updatedAtMs: 1_700_000_000_000,
  };
}

export function buildEnsembleReplaySession(
  activeLeafId: string | null = "msg_replay_u5",
): SessionSummaryDto {
  return {
    id: REPLAY_IDS.sessionId,
    characterId: REPLAY_IDS.characterId,
    personaId: REPLAY_IDS.personaId,
    title: "星尘乐队物语",
    activeLeafId,
    loopCount: 0,
    messageCount: 9,
    samplingParams: {
      contextBudgetTokens: 32_768,
      executionMode: "singularity",
      reasoningEffort: "low",
    },
    version: 1,
    createdAtMs: 1_700_000_000_000,
    updatedAtMs: 1_700_000_000_000,
  };
}

function makeReplayNode(
  id: string,
  parentId: string | null,
  role: "user" | "assistant",
  content: string,
  idx: number,
  metadata: MessageNodeDto["metadata"] = {},
): MessageNodeDto {
  return {
    id,
    sessionId: REPLAY_IDS.sessionId,
    parentId,
    role,
    content,
    siblingIndex: 0,
    siblingCount: 1,
    siblingIds: [id],
    greetingIndex: null,
    starred: false,
    metadata,
    episodeSummary: null,
    memoryExtractedAt: null,
    version: 1,
    createdAtMs: 1_700_000_000_000 + idx * 60_000,
    updatedAtMs: 1_700_000_000_000 + idx * 60_000,
  };
}

/**
 * Active ancestry up through Turn 5's user message (`*扑上去抱住她*「凛音~」`),
 * including Turn 4's telemetry (`promptTokens: 12215`, `estimatedPromptTokens: 19313`)
 * and Turn 4's off-screen mentions of `白川家主` (`order=30`) and `黑崎` (`order=7`).
 */
export function buildEnsembleTurn5Ancestry(): MessageNodeDto[] {
  return [
    makeReplayNode(
      "msg_replay_u1",
      null,
      "user",
      "*打电话给客服投诉，突然觉得声音耳熟*\n「请问是羽川学园一年级、住在赤川的白川凛音吗？」",
      1,
    ),
    makeReplayNode(
      "msg_replay_a1",
      "msg_replay_u1",
      "assistant",
      "白川凛音在呼叫中心隔断间里压低声音否认，她以为自己在赤川的住址连月丘女校的旧识黑崎都无从查到。",
      2,
      {
        modelId: "gemini-4-flash",
        promptTokens: 7_636,
        estimatedPromptTokens: 11_808,
        completionTokens: 996,
        finishReason: "stop",
      },
    ),
    makeReplayNode(
      "msg_replay_u2",
      "msg_replay_a1",
      "user",
      "「对不起啦，是我，小凛。」",
      3,
    ),
    makeReplayNode(
      "msg_replay_a2",
      "msg_replay_u2",
      "assistant",
      "凛音神色微松，提醒现在是上班时间通话有录音，今晚八点半下班后再联系。",
      4,
      {
        modelId: "gemini-4-pro-preview",
        promptTokens: 9_045,
        estimatedPromptTokens: 14_203,
        completionTokens: 2_785,
        finishReason: "stop",
      },
    ),
    makeReplayNode("msg_replay_u3", "msg_replay_a2", "user", "「嗯嗯，知道啦」", 5),
    makeReplayNode(
      "msg_replay_a3",
      "msg_replay_u3",
      "assistant",
      "八点半签退走出写字楼，凛音在路灯下发消息追问对方从何得知自己住在赤川并转入羽川学园。手机上还有黑崎发来的未读问候。",
      6,
      {
        modelId: "gemini-4-flash",
        promptTokens: 9_507,
        estimatedPromptTokens: 14_956,
        completionTokens: 935,
        finishReason: "stop",
      },
    ),
    makeReplayNode(
      "msg_replay_u4",
      "msg_replay_a3",
      "user",
      "「你家的事圈子里都知道了，不过我是问母亲才知道你也离开了家族，别人应该不知道。」",
      7,
    ),
    makeReplayNode(
      "msg_replay_a4",
      "msg_replay_u4",
      "assistant",
      "凛音想起外祖父白川家主原本想把她留在大宅，她拒绝了那条路。她在电车上刷着通勤卡往北区赤川返程，顺手划掉了月丘女校黑崎发来的问候消息。",
      8,
      {
        modelId: "gemini-4-flash",
        promptTokens: 12_215,
        estimatedPromptTokens: 19_313,
        completionTokens: 1_071,
        finishReason: "stop",
      },
    ),
    makeReplayNode(
      "msg_replay_u5",
      "msg_replay_a4",
      "user",
      "*扑上去抱住她*「凛音~」",
      9,
    ),
  ];
}
