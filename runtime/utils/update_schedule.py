"""Legacy G-first 5F:1G with an independently sampled stream per update."""
from dataclasses import dataclass, asdict

@dataclass
class UpdateSchedule:
    fake_updates: int = 0
    generator_updates: int = 0
    fake_updates_since_last_g: int = 0
    ratio: int = 5
    cycle_branch: str | None = None  # Pending update only; cleared after every commit.
    conditional_fake_updates: int = 0
    t2v_fake_updates: int = 0
    conditional_generator_updates: int = 0
    t2v_generator_updates: int = 0

    def validate(self, step):
        if type(step) is not int or step < 0:raise ValueError('Invalid public step')
        for k,v in asdict(self).items():
            if k!='cycle_branch' and (type(v) is not int or v<0):raise ValueError('Invalid counter: '+k)
        if self.ratio != 5:raise ValueError('Only legacy 5F:1G is supported')
        if self.cycle_branch not in (None,'conditional','t2v'):raise ValueError('Invalid pending branch')
        if self.generator_updates != (step+5)//6 or self.fake_updates != step-self.generator_updates:
            raise ValueError('Schedule is not legacy G-first 5F:1G')
        if self.fake_updates_since_last_g != (0 if step==0 else (step-1)%6):
            raise ValueError('Wrong phase after last G')
        for role in ('fake','generator'):
            if getattr(self,role+'_updates') != sum(getattr(self,b+'_'+role+'_updates') for b in ('conditional','t2v')):
                raise ValueError('Per-stream counters do not sum')
        return self

    def select_branch(self, branch):
        if self.cycle_branch is not None:raise ValueError('Pending update already has a stream')
        if branch not in ('conditional','t2v'):raise ValueError('Unknown stream')
        self.cycle_branch=branch
        return self.validate(self.fake_updates+self.generator_updates)

    @property
    def train_generator(self):return (self.fake_updates+self.generator_updates)%6==0

    def committed(self, train_generator):
        if self.cycle_branch is None or bool(train_generator)!=self.train_generator:
            raise ValueError('Wrong optimizer or missing stream')
        key=self.cycle_branch+('_generator_updates' if train_generator else '_fake_updates')
        setattr(self,key,getattr(self,key)+1)
        if train_generator:
            self.generator_updates+=1;self.fake_updates_since_last_g=0
        else:
            self.fake_updates+=1;self.fake_updates_since_last_g+=1
        self.cycle_branch=None
        return self.validate(self.fake_updates+self.generator_updates)

    def state_dict(self):return asdict(self)

    @classmethod
    def restore(cls,state,step):
        if set(state)!=set(cls().__dict__):raise ValueError('Schedule schema mismatch')
        return cls(**state).validate(step)

def manifest_step(manifest):
    step=manifest.get('step')
    if type(step) is not int or step<0:raise ValueError('Invalid manifest step')
    return step

def probe_due(step,generator_updates,train_generator,initial=False):
    return step==0 or step%50==0 or (generator_updates in (17,20,40) and (train_generator or initial))
