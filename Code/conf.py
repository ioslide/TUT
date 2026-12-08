from yacs.config import CfgNode as CN


def _defaults():
    cfg = CN()
    cfg.SEED = 0
    cfg.DATA_DIR = "./data"
    cfg.LOG_DIR = "./log"
    cfg.OUTPUT_DIR = "./results"
    cfg.DEBUG = False

    cfg.INPUT = CN()
    cfg.INPUT.SIZE = (224, 224)

    cfg.MODEL = CN()
    cfg.MODEL.ARCH = "resnet50"
    cfg.MODEL.PROJECTION = CN()
    cfg.MODEL.PROJECTION.EMB_DIM = 2048

    cfg.CORRUPTION = CN()
    cfg.CORRUPTION.DATASET = "imagenet"
    cfg.CORRUPTION.NUM_CLASS = 1000
    cfg.CORRUPTION.NUM_EX = 5000
    cfg.CORRUPTION.SEVERITY = [5]
    cfg.CORRUPTION.ORDER_NUM = 0
    cfg.CORRUPTION.TYPE = []

    cfg.OPTIM = CN()
    cfg.OPTIM.STEPS = 1
    cfg.OPTIM.LR = 2.5e-4
    cfg.OPTIM.METHOD = "SGD"
    cfg.OPTIM.BETA = 0.9
    cfg.OPTIM.MOMENTUM = 0.9
    cfg.OPTIM.WD = 0.0
    cfg.OPTIM.DAMPENING = 0.0
    cfg.OPTIM.NESTEROV = True

    cfg.TEST = CN()
    cfg.TEST.BATCH_SIZE = 64
    cfg.TEST.ROUNDS = 15
    cfg.TEST.NUM_WORKERS = 4

    cfg.ADAPTER = CN()
    cfg.ADAPTER.NAME = "TUT"

    cfg.ADAPTER.TUT = CN()
    cfg.ADAPTER.TUT.LOSS_TYPE = "slr"
    cfg.ADAPTER.TUT.SUP_SLR_GAMMA = 1e-8
    cfg.ADAPTER.TUT.WEIGHT_EXPONENT = 1.9
    cfg.ADAPTER.TUT.MU = 0.99
    cfg.ADAPTER.TUT.LOW_UTILITY_COUNT_PATIENCE = 20
    cfg.ADAPTER.TUT.ACT_EMA_MOMENTUM = 0.1
    cfg.ADAPTER.TUT.RESET_FRACTION = 0.01

    cfg.ADAPTER.CoTTA = CN()
    cfg.ADAPTER.CoTTA.RST = 0.001
    cfg.ADAPTER.CoTTA.AP = 0.1
    cfg.ADAPTER.CoTTA.MT = 0.999

    cfg.ADAPTER.RoTTA = CN()
    cfg.ADAPTER.RoTTA.MEMORY_SIZE = 64
    cfg.ADAPTER.RoTTA.UPDATE_FREQUENCY = 64
    cfg.ADAPTER.RoTTA.NU = 0.001
    cfg.ADAPTER.RoTTA.ALPHA = 0.05
    cfg.ADAPTER.RoTTA.LAMBDA_T = 1.0
    cfg.ADAPTER.RoTTA.LAMBDA_U = 1.0

    cfg.ADAPTER.DeYO = CN()
    cfg.ADAPTER.DeYO.REWEIGHT_ENT = True
    cfg.ADAPTER.DeYO.REWEIGHT_PLPD = True
    cfg.ADAPTER.DeYO.PLPD = 0.2
    cfg.ADAPTER.DeYO.MARGIN = 0.5
    cfg.ADAPTER.DeYO.MARGIN_E0 = 0.4
    cfg.ADAPTER.DeYO.AUG_TYPE = "patch"
    cfg.ADAPTER.DeYO.OCCLUSION_SIZE = 112
    cfg.ADAPTER.DeYO.ROW_START = 56
    cfg.ADAPTER.DeYO.COLUMN_START = 56
    cfg.ADAPTER.DeYO.PATCH_LEN = 4

    cfg.ADAPTER.TRIBE = CN()
    cfg.ADAPTER.TRIBE.ETA = 0.5
    cfg.ADAPTER.TRIBE.GAMMA = 0.5
    cfg.ADAPTER.TRIBE.H0 = 0.4
    cfg.ADAPTER.TRIBE.LAMBDA = 0.5

    for name in ("Tent", "SAR"):
        cfg.ADAPTER[name] = CN()
    return cfg


def get_cfg():
    return _defaults().clone()


cfg = get_cfg()
