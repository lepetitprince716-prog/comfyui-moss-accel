window.MOSS_DATA = {
 "test": {
  "gpu": "RTX 5080 16 GB",
  "weights": "INT8",
  "app": "ComfyUI 0.46",
  "scenes": 32,
  "prompts": 26,
  "detailPages": 64,
  "tuned": 17,
  "loraTimes": "stock"
 },
 "versions": [
  {
   "id": "original",
   "calls": 100,
   "zh": "原版 50 步",
   "en": "Original, 50 steps",
   "workflow": null,
   "usable": 17,
   "hands": [
    20,
    123
   ],
   "seconds": 16.4,
   "secondsTwoLoras": 16.3
  },
  {
   "id": "calls24",
   "calls": 24,
   "zh": "24 NFE",
   "en": "24 NFE",
   "workflow": "moss_base_ab2_24nfe",
   "usable": 12,
   "hands": [
    31,
    117
   ],
   "detail": {
    "finer": 15,
    "same": 5,
    "softer": 44
   },
   "closest": 7,
   "layout": 0.763,
   "seconds": 4.0,
   "secondsTwoLoras": 4.0
  },
  {
   "id": "calls17",
   "calls": 17,
   "zh": "17 NFE",
   "en": "17 NFE",
   "workflow": "moss_base_ab2_17nfe",
   "usable": 13,
   "hands": [
    36,
    123
   ],
   "detail": {
    "finer": 6,
    "same": 1,
    "softer": 57
   },
   "closest": 23,
   "layout": 0.806,
   "seconds": 2.9,
   "secondsTwoLoras": 2.9
  },
  {
   "id": "guide17",
   "calls": 17,
   "zh": "17 NFE + Guide LoRA",
   "en": "17 NFE + Guide LoRA",
   "workflow": "moss_base_guide_17nfe",
   "extra": "moss_base_guide_r32.safetensors",
   "usable": 18,
   "hands": [
    29,
    123
   ],
   "detail": {
    "finer": 52,
    "same": 1,
    "softer": 11
   },
   "closest": 2,
   "layout": 0.691,
   "seconds": 2.9,
   "secondsTwoLoras": 2.9
  }
 ],
 "scenes": [
  {
   "id": "violinist",
   "zh": "雨后石桥上的小提琴手",
   "en": "Violinist on a wet stone bridge",
   "lookZh": "手部与琴弓",
   "lookEn": "Hands and bow",
   "width": 1024,
   "height": 1024,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/violinist-original.webp",
     "small": "img/violinist-original-s.webp"
    },
    "calls24": {
     "full": "img/violinist-calls24.webp",
     "small": "img/violinist-calls24-s.webp"
    },
    "calls17": {
     "full": "img/violinist-calls17.webp",
     "small": "img/violinist-calls17-s.webp"
    },
    "guide17": {
     "full": "img/violinist-guide17.webp",
     "small": "img/violinist-guide17-s.webp"
    }
   }
  },
  {
   "id": "painter",
   "zh": "海崖边写生的画家",
   "en": "Painter above the bay",
   "lookZh": "手部与远景",
   "lookEn": "Hands and distance",
   "width": 1248,
   "height": 832,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/painter-original.webp",
     "small": "img/painter-original-s.webp"
    },
    "calls24": {
     "full": "img/painter-calls24.webp",
     "small": "img/painter-calls24-s.webp"
    },
    "calls17": {
     "full": "img/painter-calls17.webp",
     "small": "img/painter-calls17-s.webp"
    },
    "guide17": {
     "full": "img/painter-guide17.webp",
     "small": "img/painter-guide17-s.webp"
    }
   }
  },
  {
   "id": "restorer",
   "zh": "烛光下的修复师",
   "en": "Restorer by candlelight",
   "lookZh": "暗部",
   "lookEn": "Dark areas",
   "width": 832,
   "height": 1248,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/restorer-original.webp",
     "small": "img/restorer-original-s.webp"
    },
    "calls24": {
     "full": "img/restorer-calls24.webp",
     "small": "img/restorer-calls24-s.webp"
    },
    "calls17": {
     "full": "img/restorer-calls17.webp",
     "small": "img/restorer-calls17-s.webp"
    },
    "guide17": {
     "full": "img/restorer-guide17.webp",
     "small": "img/restorer-guide17-s.webp"
    }
   }
  },
  {
   "id": "glasshouse",
   "zh": "维多利亚温室",
   "en": "Victorian glasshouse",
   "lookZh": "纵深",
   "lookEn": "Depth",
   "width": 1248,
   "height": 832,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/glasshouse-original.webp",
     "small": "img/glasshouse-original-s.webp"
    },
    "calls24": {
     "full": "img/glasshouse-calls24.webp",
     "small": "img/glasshouse-calls24-s.webp"
    },
    "calls17": {
     "full": "img/glasshouse-calls17.webp",
     "small": "img/glasshouse-calls17-s.webp"
    },
    "guide17": {
     "full": "img/glasshouse-guide17.webp",
     "small": "img/glasshouse-guide17-s.webp"
    }
   }
  },
  {
   "id": "fencers",
   "zh": "体育馆中的击剑",
   "en": "Fencers in the hall",
   "lookZh": "双人动作",
   "lookEn": "Two figures in motion",
   "width": 1248,
   "height": 832,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/fencers-original.webp",
     "small": "img/fencers-original-s.webp"
    },
    "calls24": {
     "full": "img/fencers-calls24.webp",
     "small": "img/fencers-calls24-s.webp"
    },
    "calls17": {
     "full": "img/fencers-calls17.webp",
     "small": "img/fencers-calls17-s.webp"
    },
    "guide17": {
     "full": "img/fencers-guide17.webp",
     "small": "img/fencers-guide17-s.webp"
    }
   }
  },
  {
   "id": "sextant",
   "zh": "校准六分仪",
   "en": "Setting a brass sextant",
   "lookZh": "手部与细小零件",
   "lookEn": "Hands and small parts",
   "width": 1024,
   "height": 1024,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/sextant-original.webp",
     "small": "img/sextant-original-s.webp"
    },
    "calls24": {
     "full": "img/sextant-calls24.webp",
     "small": "img/sextant-calls24-s.webp"
    },
    "calls17": {
     "full": "img/sextant-calls17.webp",
     "small": "img/sextant-calls17-s.webp"
    },
    "guide17": {
     "full": "img/sextant-guide17.webp",
     "small": "img/sextant-guide17-s.webp"
    }
   }
  },
  {
   "id": "calligrapher",
   "zh": "磨墨的书法家",
   "en": "Calligrapher grinding ink",
   "lookZh": "水墨笔触",
   "lookEn": "Ink wash",
   "width": 832,
   "height": 1248,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/calligrapher-original.webp",
     "small": "img/calligrapher-original-s.webp"
    },
    "calls24": {
     "full": "img/calligrapher-calls24.webp",
     "small": "img/calligrapher-calls24-s.webp"
    },
    "calls17": {
     "full": "img/calligrapher-calls17.webp",
     "small": "img/calligrapher-calls17-s.webp"
    },
    "guide17": {
     "full": "img/calligrapher-guide17.webp",
     "small": "img/calligrapher-guide17-s.webp"
    }
   }
  },
  {
   "id": "snow-platform",
   "zh": "雪中站台",
   "en": "Snowy platform",
   "lookZh": "雪景与面部",
   "lookEn": "Snow and face",
   "width": 832,
   "height": 1248,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/snow-platform-original.webp",
     "small": "img/snow-platform-original-s.webp"
    },
    "calls24": {
     "full": "img/snow-platform-calls24.webp",
     "small": "img/snow-platform-calls24-s.webp"
    },
    "calls17": {
     "full": "img/snow-platform-calls17.webp",
     "small": "img/snow-platform-calls17-s.webp"
    },
    "guide17": {
     "full": "img/snow-platform-guide17.webp",
     "small": "img/snow-platform-guide17-s.webp"
    }
   }
  },
  {
   "id": "express-sign",
   "zh": "09 号快线检票口",
   "en": "Express 09 gate",
   "lookZh": "招牌文字",
   "lookEn": "Sign lettering",
   "width": 1248,
   "height": 832,
   "loras": 0,
   "pictures": {
    "original": {
     "full": "img/express-sign-original.webp",
     "small": "img/express-sign-original-s.webp"
    },
    "calls24": {
     "full": "img/express-sign-calls24.webp",
     "small": "img/express-sign-calls24-s.webp"
    },
    "calls17": {
     "full": "img/express-sign-calls17.webp",
     "small": "img/express-sign-calls17-s.webp"
    },
    "guide17": {
     "full": "img/express-sign-guide17.webp",
     "small": "img/express-sign-guide17-s.webp"
    }
   }
  },
  {
   "id": "red-ribbon",
   "zh": "丈量红缎带",
   "en": "Measuring red ribbon",
   "lookZh": "加载两个 LoRA",
   "lookEn": "Two LoRAs",
   "width": 1024,
   "height": 1024,
   "loras": 2,
   "pictures": {
    "original": {
     "full": "img/red-ribbon-original.webp",
     "small": "img/red-ribbon-original-s.webp"
    },
    "calls24": {
     "full": "img/red-ribbon-calls24.webp",
     "small": "img/red-ribbon-calls24-s.webp"
    },
    "calls17": {
     "full": "img/red-ribbon-calls17.webp",
     "small": "img/red-ribbon-calls17-s.webp"
    },
    "guide17": {
     "full": "img/red-ribbon-guide17.webp",
     "small": "img/red-ribbon-guide17-s.webp"
    }
   }
  },
  {
   "id": "soda-bar",
   "zh": "吧台旁的苏打水",
   "en": "Soda at the bar",
   "lookZh": "加载两个 LoRA",
   "lookEn": "Two LoRAs",
   "width": 832,
   "height": 1248,
   "loras": 2,
   "pictures": {
    "original": {
     "full": "img/soda-bar-original.webp",
     "small": "img/soda-bar-original-s.webp"
    },
    "calls24": {
     "full": "img/soda-bar-calls24.webp",
     "small": "img/soda-bar-calls24-s.webp"
    },
    "calls17": {
     "full": "img/soda-bar-calls17.webp",
     "small": "img/soda-bar-calls17-s.webp"
    },
    "guide17": {
     "full": "img/soda-bar-guide17.webp",
     "small": "img/soda-bar-guide17-s.webp"
    }
   }
  }
 ],
 "keep": {
  "votes": 64,
  "original": 47,
  "calls24": 49,
  "calls17": 50
 }
};
