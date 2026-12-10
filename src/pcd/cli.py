import argparse,json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['tracking','probe','visual_train','visual_test','smoke','train','submit'])
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=16)
    args=p.parse_args()
    if args.stage=='tracking':
        from .features import prepare_tracking
        prepare_tracking()
    elif args.stage.startswith('visual') or args.stage=='probe':
        from .visual import extract_visual
        if args.stage=='probe':extract_visual('train',plays=['58168_003392'],limit_steps=5,audit=True)
        else:extract_visual(args.stage.split('_')[1])
    elif args.stage=='smoke':
        from .train import smoke_test
        smoke_test()
    elif args.stage=='train':
        from .train import train_model
        train_model(args.epochs,args.batch_size)
    else:
        from .train import submit_predictions
        submit_predictions()

if __name__=='__main__':main()
